// WebGL2 renderer: instanced-quad EWA splats evaluated entirely in the vertex shader, plus the studio
// overlays (ground grid, line segments, wipe divider). The GLSL mirrors fourd-math.js.

import {
  FRUSTUM_SLACK, MARGINAL_CUTOFF, MAX_ALPHA, MIN_ALPHA, NEAR_Z, PIXEL_VARIANCE,
  SH_C0, SH_C1, SH_C2, SH_C3,
} from './fourd-math.js';

export const MODES = ['rgb', 'levels', 'residual', 'velocity', 'support', 'rings', 'depth'];

/** L0..L5. An ordered ramp whose pairs stay distinct on light and dark surfaces. */
export const LEVEL_COLORS = ['#64748b', '#2563eb', '#297d77', '#65a30d', '#d97706', '#dc2626'];

/** Colour ramp for velocity, temporal support and depth: viridis at eight even stops. */
export const RAMP = ['#440154', '#46327e', '#365c8d', '#277f8e', '#1fa187', '#4ac16d', '#a0da39', '#fde725'];

/** sigma_t shown at the two ends of the temporal-support ramp, in clip lengths. */
export const SUPPORT_RANGE = [0.003, 1];

export const parseColor = (hex) => [1, 3, 5].map((k) => parseInt(hex.slice(k, k + 2), 16) / 255);

const TEXTURE_WIDTH = 4096;
const GEOMETRY_TEXELS = 5;                 // RGBA32UI texels per Gaussian, packed in packGeometry()
const GEOMETRY_PER_ROW = Math.floor(TEXTURE_WIDTH / GEOMETRY_TEXELS);
const QUADS_PER_INSTANCE = 128;
const RING_SIGMA = 2;
const PIXEL_FOOTPRINT = 1 / 12;             // variance of a pixel's own area
const TILE_SIZE = 16;                       // of the CUDA rasterizer, in pixels of the training pictures
const TILE_FACTOR = 0.5;                    // its --tile_mult for a 4D scene that does not say

const float = (v) => (Number.isInteger(v) ? v.toFixed(1) : String(v));
const colorTable = (colors) => `vec3[](${colors.map((hex) => `vec3(${parseColor(hex).map(float)})`)})`;

const SPLAT_VERTEX = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
precision highp usampler2D;

uniform usampler2D uOrder, uGeometry;
uniform sampler2D uRows;
uniform mat3 uW2C;
uniform vec3 uEye;
uniform vec2 uViewport, uDepthRange;
uniform float uFocal, uTime, uScale, uOpacityGain, uOpacityMin, uResidualGain, uVelocityRange, uTrainScale, uTileFactor;
uniform int uDrawn, uMode, uCap;

out vec2 vOffset;                          // quad position in standard deviations
flat out vec4 vColor;                      // rgb, opacity at time t
flat out vec2 vSigma;                      // pixels per standard deviation along the quad axes
flat out vec2 vAxis;                       // direction of the first one, y down
flat out float vCore;                      // squared radius drawn in full, in standard deviations

const vec3 LEVEL_COLORS[6] = ${colorTable(LEVEL_COLORS)};
const vec3 RAMP[8] = ${colorTable(RAMP)};

vec3 ramp(float x) {
  float s = clamp(x, 0.0, 1.0) * 7.0;
  int k = min(int(s), 6);
  return mix(RAMP[k], RAMP[k + 1], s - float(k));
}

vec3 row(int index) {
  return texelFetch(uRows, ivec2(index % ${TEXTURE_WIDTH}, index / ${TEXTURE_WIDTH}), 0).rgb;
}

// computeColorFromSH: everything above DC, for the bands at or below \`level\`.
vec3 restColor(int base, int level, vec3 d, float tMean) {
  float x = d.x, y = d.y, z = d.z, xx = x * x, yy = y * y, zz = z * z;
  float B[16];
  B[0] = ${float(SH_C0)};
  B[1] = ${float(-SH_C1)} * y;
  B[2] = ${float(SH_C1)} * z;
  B[3] = ${float(-SH_C1)} * x;
  B[4] = ${float(SH_C2[0])} * x * y;
  B[5] = ${float(SH_C2[1])} * y * z;
  B[6] = ${float(SH_C2[2])} * (2.0 * zz - xx - yy);
  B[7] = ${float(SH_C2[3])} * x * z;
  B[8] = ${float(SH_C2[4])} * (xx - yy);
  B[9] = ${float(SH_C3[0])} * y * (3.0 * xx - yy);
  B[10] = ${float(SH_C3[1])} * x * y * z;
  B[11] = ${float(SH_C3[2])} * y * (4.0 * zz - xx - yy);
  B[12] = ${float(SH_C3[3])} * z * (2.0 * zz - 3.0 * xx - 3.0 * yy);
  B[13] = ${float(SH_C3[4])} * x * (4.0 * zz - xx - yy);
  B[14] = ${float(SH_C3[5])} * z * (xx - yy);
  B[15] = ${float(SH_C3[6])} * x * (xx - 3.0 * yy);

  vec3 rgb = vec3(0.0);
  int degree = min(level, 3);
  int angularRows = degree * (degree + 2);
  for (int r = 0; r < angularRows; r++) rgb += B[r + 1] * row(base + r);
  for (int k = 1; k <= level - 3; k++) {
    vec3 block = vec3(0.0);
    int first = base + 15 + (k - 1) * 16;
    for (int i = 0; i < 16; i++) block += B[i] * row(first + i);
    rgb += cos(6.283185307179586 * float(k) * (tMean - uTime)) * block;
  }
  return rgb;
}

void main() {
  gl_Position = vec4(0.0, 0.0, 2.0, 1.0);  // outside the clip volume unless the splat survives every test
  int slot = gl_InstanceID * ${QUADS_PER_INSTANCE} + gl_VertexID / 4;
  if (slot >= uDrawn) return;
  int id = int(texelFetch(uOrder, ivec2(slot % ${TEXTURE_WIDTH}, slot / ${TEXTURE_WIDTH}), 0).r);
  ivec2 at = ivec2(id % ${GEOMETRY_PER_ROW} * ${GEOMETRY_TEXELS}, id / ${GEOMETRY_PER_ROW});
  vec4 mean = uintBitsToFloat(texelFetch(uGeometry, at, 0));                       // xyz, alpha0
  vec4 covA = uintBitsToFloat(texelFetch(uGeometry, at + ivec2(1, 0), 0));         // c00 c01 c02 c11
  vec4 covB = uintBitsToFloat(texelFetch(uGeometry, at + ivec2(2, 0), 0));         // c12 c22 cov_t mu_t
  vec4 drift = uintBitsToFloat(texelFetch(uGeometry, at + ivec2(3, 0), 0));        // drift

  float dt = uTime - covB.w;
  float marginal = exp(-0.5 * dt * dt / covB.z);
  float opacity = mean.w * marginal;
  if (marginal <= ${float(MARGINAL_CUTOFF)} || opacity < uOpacityMin) return;
  opacity = min(opacity * uOpacityGain, 1.0);
  if (opacity < ${float(MIN_ALPHA)}) return;

  vec3 p = uW2C * (mean.xyz + drift.xyz * dt - uEye);
  if (p.z <= ${float(NEAR_Z)}) return;
  vec2 limit = ${float(FRUSTUM_SLACK)} * uViewport / (2.0 * uFocal);
  vec2 slope = clamp(p.xy / p.z, -limit, limit);
  mat3 W = transpose(uW2C);                                                        // columns = rows of W2C
  vec3 u = uFocal / p.z * uScale * (W[0] - slope.x * W[2]);
  vec3 v = uFocal / p.z * uScale * (W[1] - slope.y * W[2]);
  mat3 cov = mat3(covA.xyz, covA.y, covA.w, covB.x, covA.z, covB.xy);
  vec3 covU = cov * u, covV = cov * v;
  // The low-pass of training is a pixel's own area and a blur on top. Pixels of a finer canvas are smaller, but that blur
  // has to keep its size in the scene, or splats turn too thin.
  float lowPass = ${float(PIXEL_FOOTPRINT)} + ${float(PIXEL_VARIANCE - PIXEL_FOOTPRINT)} * max(1.0, uTrainScale * uTrainScale);
  float a = dot(u, covU) + lowPass, b = dot(v, covU), c = dot(v, covV) + lowPass;

  float half_ = 0.5 * (a - c), radius = length(vec2(half_, b));
  vec2 sigma = sqrt(vec2(0.5 * (a + c) + radius, max(0.5 * (a + c) - radius, lowPass)));
  vec2 axis = half_ >= 0.0 ? vec2(half_ + radius, b) : vec2(b, radius - half_);
  axis = radius > 0.0 ? normalize(axis) : vec2(1.0, 0.0);

  bool rings = uMode == ${MODES.indexOf('rings')};
  // Fragments beyond the 1/255 contour are discarded, so the quad stops there.
  float contour = 2.0 * log(255.0 * opacity);
  vec2 extent = rings ? ${float(RING_SIGMA)} + 1.5 / sigma : vec2(sqrt(contour));
  vec2 center = uFocal * p.xy / p.z;
  if (any(greaterThan(abs(center), 0.5 * uViewport + length(extent * sigma)))) return;

  vOffset = extent * vec2((gl_VertexID & 1) * 2 - 1, (gl_VertexID & 2) - 1);
  vSigma = sigma;
  vAxis = axis;
  vCore = uTileFactor * contour;
  vec2 pixel = center + vOffset.x * sigma.x * axis + vOffset.y * sigma.y * vec2(-axis.y, axis.x);
  gl_Position = vec4(pixel / (0.5 * uViewport) * vec2(1.0, -1.0), 0.0, 1.0);

  uvec4 tail = texelFetch(uGeometry, at + ivec2(4, 0), 0);                         // dc, row pointer << 3 | level
  int level = int(tail.w & 7u);
  vec3 color;
  if (uMode == ${MODES.indexOf('levels')}) {
    color = LEVEL_COLORS[min(level, uCap)];
  } else if (uMode == ${MODES.indexOf('velocity')}) {
    color = ramp(length(drift.xyz) / uVelocityRange);
  } else if (uMode == ${MODES.indexOf('support')}) {
    color = ramp(log(${float(SUPPORT_RANGE[1])} / sqrt(covB.z)) / ${float(Math.log(SUPPORT_RANGE[1] / SUPPORT_RANGE[0]))});
  } else if (uMode == ${MODES.indexOf('depth')}) {
    color = ramp(log(uDepthRange.y / p.z) / log(uDepthRange.y / uDepthRange.x));
  } else {
    // The view direction starts from the canonical mean, not the drifted one (forward.cu).
    vec3 dc = ${float(SH_C0)} * uintBitsToFloat(tail.xyz) + 0.5;
    vec3 rest = restColor(int(tail.w >> 3u), min(level, uCap), normalize(mean.xyz - uEye), covB.w);
    color = max(dc + rest, 0.0);
    if (uMode == ${MODES.indexOf('residual')}) color = uResidualGain * abs(color - max(dc, 0.0));
  }
  vColor = vec4(color, opacity);
}`;

const SPLAT_FRAGMENT = `#version 300 es
precision highp float;
in vec2 vOffset;
flat in vec4 vColor;
flat in vec2 vSigma, vAxis;
flat in float vCore;
uniform float uTrainScale;
out vec4 fragColor;

void main() {
#ifdef RINGS
  float r = length(vOffset);
  float pixel = max(fwidth(r), 1e-6);
  float ring = 1.0 - smoothstep(0.5, 1.3, abs(r - ${float(RING_SIGMA)}) / pixel);
  float core = 1.0 - smoothstep(0.8, 1.6, length(vOffset * vSigma));
  float fill = r < ${float(RING_SIGMA)} ? 0.05 : 0.0;
  float alpha = max(max(0.8 * ring, core), fill) * sqrt(vColor.a);
#else
  float q = dot(vOffset, vOffset);
  float alpha = min(${float(MAX_ALPHA)}, vColor.a * exp(-0.5 * q));
  // The CUDA rasterizer draws a splat only in the tiles that its ellipse, shrunk by --tile_mult, touches, and training
  // relies on it. Such tiles would show as blocks in a free view, so alpha fades over the size of a tile instead, about
  // as often as a tile at a random place would reach this pixel.
  if (q > vCore) {
    float r = sqrt(q);
    vec2 slope = vOffset / (vSigma * r);
    slope = slope.x * vAxis + slope.y * vec2(-vAxis.y, vAxis.x);                   // of r, per pixel
    alpha *= 1.0 - smoothstep(0.0, ${float(TILE_SIZE)} * uTrainScale * (abs(slope.x) + abs(slope.y)), r - sqrt(vCore));
  }
#endif
  if (alpha < ${float(MIN_ALPHA)}) discard;
  fragColor = vec4(vColor.rgb * alpha, alpha);
}`;

const FULLSCREEN_VERTEX = `#version 300 es
void main() {
  gl_Position = vec4(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0, 0.0, 1.0);
}`;

const GRID_FRAGMENT = `#version 300 es
precision highp float;
uniform mat3 uW2C;
uniform vec3 uEye, uUp, uAxisA, uAxisB, uColor;
uniform vec2 uViewport;
uniform float uFocal, uHeight, uSpacing;
out vec4 fragColor;

float lines(vec2 p, float width) {
  vec2 w = fwidth(p);
  vec2 d = abs(fract(p - 0.5) - 0.5) / w;
  vec2 line = (1.0 - smoothstep(width - 0.5, width + 0.5, d)) * (1.0 - smoothstep(0.2, 0.6, w));
  return max(line.x, line.y);
}

void main() {
  vec2 pixel = vec2(gl_FragCoord.x, uViewport.y - gl_FragCoord.y) - 0.5 * uViewport;
  vec3 ray = vec3(pixel / uFocal, 1.0) * uW2C;                 // row vector times W2C = C2W * column
  float travel = (uHeight - dot(uEye, uUp)) / dot(ray, uUp);
  vec3 hit = uEye + ray * travel;
  vec2 p = vec2(dot(hit, uAxisA), dot(hit, uAxisB)) / uSpacing;
  float strength = max(0.16 * lines(p, 0.6), 0.34 * lines(p / 10.0, 0.7));
  float fade = exp(-length(ray * travel) / (uSpacing * 45.0));
  if (travel <= 0.0) discard;
  float alpha = strength * fade;
  fragColor = vec4(uColor * alpha, alpha);
}`;

const RESOLVE_FRAGMENT = `#version 300 es
precision highp float;
uniform highp sampler2D uAccumulated;
uniform vec3 uBackground;
out vec4 fragColor;
void main() {
  vec4 sum = texelFetch(uAccumulated, ivec2(gl_FragCoord.xy), 0);
  fragColor = vec4(min(sum.rgb + (1.0 - sum.a) * uBackground, 1.0), 1.0);
}`;

const SEGMENT_VERTEX = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aFrom;
layout(location = 1) in vec3 aTo;
layout(location = 2) in vec4 aColor;
layout(location = 3) in float aWidth;
uniform mat3 uW2C;
uniform vec3 uEye;
uniform vec2 uViewport;
uniform float uFocal, uPixelRatio;
out float vAcross;
flat out float vHalf;
flat out vec4 vColor;

void main() {
  vec3 p = uW2C * (aFrom - uEye), q = uW2C * (aTo - uEye);
  gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
  const float near = 0.01;
  if (max(p.z, q.z) <= near) return;
  if (p.z < near) p = mix(q, p, (q.z - near) / (q.z - p.z));
  if (q.z < near) q = mix(p, q, (p.z - near) / (p.z - q.z));
  vec2 a = uFocal * p.xy / p.z, b = uFocal * q.xy / q.z;
  vec2 along = b - a;
  along = length(along) > 1e-4 ? normalize(along) : vec2(1.0, 0.0);
  vHalf = 0.5 * aWidth * uPixelRatio;
  vAcross = ((gl_VertexID & 1) == 0 ? -1.0 : 1.0) * (vHalf + 1.0);
  bool atEnd = gl_VertexID >= 2;
  vec2 pixel = (atEnd ? b : a) + vec2(-along.y, along.x) * vAcross + along * (atEnd ? vHalf : -vHalf);
  gl_Position = vec4(pixel / (0.5 * uViewport) * vec2(1.0, -1.0), 0.0, 1.0);
  vColor = aColor;
}`;

const SEGMENT_FRAGMENT = `#version 300 es
precision highp float;
in float vAcross;
flat in float vHalf;
flat in vec4 vColor;
out vec4 fragColor;
void main() {
  float alpha = vColor.a * clamp(vHalf + 0.5 - abs(vAcross), 0.0, 1.0);
  fragColor = vec4(vColor.rgb * alpha, alpha);
}`;

const SEGMENT_FLOATS = 11;

/** World-space line segments collected each frame for Renderer.render(). */
export class Segments {
  data = [];

  add(from, to, color, alpha = 1, width = 1.5) {
    this.data.push(...from, ...to, ...color, alpha, width);
  }

  polyline(points, color, alpha, width) {
    for (let k = 1; k < points.length; k++) this.add(points[k - 1], points[k], color, alpha, width);
  }

  /** Camera wireframe: the four image corners at `depth`, the edges to the eye and an "up" tick. */
  frustum({ eye, rotation: R, width, height, fovY }, depth, color, alpha, lineWidth) {
    const h = depth * Math.tan(fovY / 2), w = h * width / height;
    const at = (x, y) => [0, 1, 2].map((r) => eye[r] + R[r * 3] * x + R[r * 3 + 1] * y + R[r * 3 + 2] * depth);
    const corners = [at(-w, -h), at(w, -h), at(w, h), at(-w, h)];
    this.polyline([...corners, corners[0]], color, alpha, lineWidth);
    for (const corner of corners) this.add(eye, corner, color, alpha * 0.6, lineWidth);
    this.polyline([at(-w * 0.35, -h * 1.12), at(0, -h * 1.5), at(w * 0.35, -h * 1.12)], color, alpha, lineWidth);
  }

  /** The three principal ellipses of a Gaussian; `axes` are its scaled principal axes. */
  ellipsoid(center, axes, color, alpha, width) {
    for (let plane = 0; plane < 3; plane++) {
      const u = axes[plane], v = axes[(plane + 1) % 3];
      const points = Array.from({ length: 49 }, (_, k) => {
        const cos = Math.cos(k * Math.PI / 24), sin = Math.sin(k * Math.PI / 24);
        return center.map((x, r) => x + cos * u[r] + sin * v[r]);
      });
      this.polyline(points, color, alpha, width);
    }
  }
}

export class Renderer {
  constructor(canvas) {
    this.canvas = canvas;
    const gl = this.gl = canvas.getContext('webgl2', { alpha: false, antialias: false, depth: false, powerPreference: 'high-performance' });
    if (!gl) throw new Error('This browser does not provide WebGL2');
    // Float accumulation keeps per-splat colours above 1 until the final clamp, as the CUDA rasterizer does.
    this.floatTarget = Boolean(gl.getExtension('EXT_color_buffer_float'));
    this.programs = {
      splat: this.#program(SPLAT_VERTEX, SPLAT_FRAGMENT),
      rings: this.#program(SPLAT_VERTEX, SPLAT_FRAGMENT.replace('es\n', 'es\n#define RINGS\n')),
      grid: this.#program(FULLSCREEN_VERTEX, GRID_FRAGMENT),
      resolve: this.#program(FULLSCREEN_VERTEX, RESOLVE_FRAGMENT),
      segment: this.#program(SEGMENT_VERTEX, SEGMENT_FRAGMENT),
    };
    this.emptyArray = gl.createVertexArray();
    this.quadArray = gl.createVertexArray();
    gl.bindVertexArray(this.quadArray);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, Uint16Array.from({ length: QUADS_PER_INSTANCE * 6 },
      (_, k) => Math.floor(k / 6) * 4 + [0, 1, 2, 2, 1, 3][k % 6]), gl.STATIC_DRAW);

    this.segmentArray = gl.createVertexArray();
    this.segmentBuffer = gl.createBuffer();
    gl.bindVertexArray(this.segmentArray);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.segmentBuffer);
    [[3, 0], [3, 3], [4, 6], [1, 10]].forEach(([size, offset], location) => {
      gl.enableVertexAttribArray(location);
      gl.vertexAttribPointer(location, size, gl.FLOAT, false, SEGMENT_FLOATS * 4, offset * 4);
      gl.vertexAttribDivisor(location, 1);
    });

    this.accumulation = gl.createFramebuffer();
    this.textures = {};
    this.drawn = 0;
    gl.disable(gl.DEPTH_TEST);
    gl.blendFuncSeparate(gl.ONE, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  }

  #program(vertexSource, fragmentSource) {
    const gl = this.gl;
    const handle = gl.createProgram();
    for (const [type, source] of [[gl.VERTEX_SHADER, vertexSource], [gl.FRAGMENT_SHADER, fragmentSource]]) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      gl.attachShader(handle, shader);
    }
    gl.linkProgram(handle);
    if (!gl.getProgramParameter(handle, gl.LINK_STATUS)) {
      const logs = gl.getAttachedShaders(handle).map((shader) => gl.getShaderInfoLog(shader));
      throw new Error(`Shader build failed: ${[gl.getProgramInfoLog(handle), ...logs].join('\n')}`);
    }
    const uniforms = {};
    for (let k = 0; k < gl.getProgramParameter(handle, gl.ACTIVE_UNIFORMS); k++) {
      const { name } = gl.getActiveUniform(handle, k);
      uniforms[name] = gl.getUniformLocation(handle, name);
    }
    return { handle, uniforms };
  }

  #replaceTexture(name, internalFormat, width, height) {
    const gl = this.gl;
    gl.deleteTexture(this.textures[name]);
    const texture = this.textures[name] = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texStorage2D(gl.TEXTURE_2D, 1, internalFormat, width, Math.max(1, height));
    for (const filter of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, filter, gl.NEAREST);
    return texture;
  }

  /** Uploads `texels` consecutive texels, starting at texel 0, to the bound TEXTURE_WIDTH-wide texture. */
  #uploadLinear(format, type, data, texels, channels) {
    const gl = this.gl;
    const rows = Math.floor(texels / TEXTURE_WIDTH), rest = texels % TEXTURE_WIDTH;
    if (rows) gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, TEXTURE_WIDTH, rows, format, type, data, 0);
    if (rest) gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, rows, rest, 1, format, type, data, rows * TEXTURE_WIDTH * channels);
  }

  /** Uploads a scene. One that exceeds the texture limit is refused before the current one is touched. */
  setModel(model) {
    const gl = this.gl;
    this.tileFactor = model.is4D ? TILE_FACTOR : 1;
    const rowTexels = model.sh.length / 3;
    const rowsHeight = Math.ceil(rowTexels / TEXTURE_WIDTH), geometryHeight = Math.ceil(model.count / GEOMETRY_PER_ROW);
    const limit = gl.getParameter(gl.MAX_TEXTURE_SIZE);
    if (Math.max(rowsHeight, geometryHeight) > limit) throw new Error(`the scene is larger than this GPU's ${limit} px texture limit`);
    this.drawn = 0;
    this.#replaceTexture('order', gl.R32UI, TEXTURE_WIDTH, Math.ceil(model.count / TEXTURE_WIDTH));
    this.#replaceTexture('rows', gl.RGB32F, TEXTURE_WIDTH, rowsHeight);
    this.#uploadLinear(gl.RGB, gl.FLOAT, model.sh, rowTexels, 3);
    this.#replaceTexture('geometry', gl.RGBA32UI, TEXTURE_WIDTH, geometryHeight);
    this.#packGeometry(model);
    const error = gl.getError();
    if (error !== gl.NO_ERROR) throw new Error(`The GPU could not store the scene (WebGL error 0x${error.toString(16)})`);
  }

  /** Interleaves the baked slice into the bound RGBA32UI texture, a few rows at a time. */
  #packGeometry({ count, xyz, alpha0, cov6, covT, tMean, drift, dc, rowPtr, levels }) {
    const gl = this.gl;
    const batchRows = 64, stride = GEOMETRY_TEXELS * 4;
    const bits = new Uint32Array(batchRows * TEXTURE_WIDTH * 4);
    const values = new Float32Array(bits.buffer);
    for (let row = 0; row * GEOMETRY_PER_ROW < count; row += batchRows) {
      const first = row * GEOMETRY_PER_ROW;
      const n = Math.min(count - first, batchRows * GEOMETRY_PER_ROW);
      for (let k = 0; k < n; k++) {
        const i = first + k, i3 = i * 3, i6 = i * 6;
        const o = Math.floor(k / GEOMETRY_PER_ROW) * TEXTURE_WIDTH * 4 + k % GEOMETRY_PER_ROW * stride;
        values[o] = xyz[i3]; values[o + 1] = xyz[i3 + 1]; values[o + 2] = xyz[i3 + 2]; values[o + 3] = alpha0[i];
        for (let c = 0; c < 6; c++) values[o + 4 + c] = cov6[i6 + c];
        values[o + 10] = covT[i]; values[o + 11] = tMean[i];
        values[o + 12] = drift[i3]; values[o + 13] = drift[i3 + 1]; values[o + 14] = drift[i3 + 2];
        values[o + 16] = dc[i3]; values[o + 17] = dc[i3 + 1]; values[o + 18] = dc[i3 + 2];
        bits[o + 19] = rowPtr[i] * 8 + levels[i];
      }
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, row, TEXTURE_WIDTH, Math.ceil(n / GEOMETRY_PER_ROW), gl.RGBA_INTEGER, gl.UNSIGNED_INT, bits);
    }
  }

  setOrder(order, drawn) {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.textures.order);
    this.#uploadLinear(gl.RED_INTEGER, gl.UNSIGNED_INT, order, drawn, 1);
    this.drawn = drawn;
  }

  resize(width, height) {
    if (this.canvas.width === width && this.canvas.height === height && this.textures.accumulated) return;
    const gl = this.gl;
    this.canvas.width = width;
    this.canvas.height = height;
    const texture = this.#replaceTexture('accumulated', this.floatTarget ? gl.RGBA16F : gl.RGBA8, width, height);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.accumulation);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
  }

  #use(name, view) {
    const gl = this.gl;
    const { handle, uniforms } = this.programs[name];
    gl.useProgram(handle);
    if (view) {
      gl.uniformMatrix3fv(uniforms.uW2C, true, view.w2c);
      gl.uniform3fv(uniforms.uEye, view.eye);
      gl.uniform2f(uniforms.uViewport, view.width, view.height);
      gl.uniform1f(uniforms.uFocal, view.focal);
    }
    return uniforms;
  }

  /**
   * Draws one frame.
   *   view        { eye, w2c, focal, width, height }      time   playback time in [0, 1]
   *   panes       [{ mode, cap, from, to }]               horizontal slices of the canvas, as fractions
   *   display     { scale, opacityGain, opacityMin, residualGain, velocityRange, depthRange }
   *   background  rgb      grid  { up, axisA, axisB, height, spacing } or null
   *   segments    Segments or null                        pixelRatio  device pixels per CSS pixel
   *   training    { focal, tileFactor } of the training pictures, as far as known
   */
  render({ view, time, panes, display, background, grid, segments, pixelRatio, training }) {
    const gl = this.gl;
    const { focal = view.focal, tileFactor = this.tileFactor } = training ?? {};
    gl.viewport(0, 0, view.width, view.height);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.accumulation);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND);

    if (grid) {
      const u = this.#use('grid', view);
      gl.uniform3fv(u.uUp, grid.up);
      gl.uniform3fv(u.uAxisA, grid.axisA);
      gl.uniform3fv(u.uAxisB, grid.axisB);
      gl.uniform3fv(u.uColor, background[0] > 0.5 ? [0.1, 0.13, 0.17] : [0.62, 0.72, 0.82]);
      gl.uniform1f(u.uHeight, grid.height);
      gl.uniform1f(u.uSpacing, grid.spacing);
      gl.bindVertexArray(this.emptyArray);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    gl.bindVertexArray(this.quadArray);
    ['order', 'geometry', 'rows'].forEach((name, unit) => {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, this.textures[name]);
    });
    gl.activeTexture(gl.TEXTURE0);
    gl.enable(gl.SCISSOR_TEST);
    for (const { mode, cap, from, to } of panes) {
      const left = Math.round(from * view.width);
      gl.scissor(left, 0, Math.round(to * view.width) - left, view.height);
      const u = this.#use(mode === 'rings' ? 'rings' : 'splat', view);
      gl.uniform1i(u.uOrder, 0);
      gl.uniform1i(u.uGeometry, 1);
      gl.uniform1i(u.uRows, 2);
      gl.uniform1i(u.uDrawn, this.drawn);
      gl.uniform1i(u.uMode, MODES.indexOf(mode));
      gl.uniform1i(u.uCap, cap);
      gl.uniform1f(u.uTime, time);
      gl.uniform1f(u.uTrainScale, view.focal / focal);
      gl.uniform1f(u.uTileFactor, tileFactor);
      gl.uniform1f(u.uScale, display.scale);
      gl.uniform1f(u.uOpacityGain, display.opacityGain);
      gl.uniform1f(u.uOpacityMin, display.opacityMin);
      gl.uniform1f(u.uResidualGain, display.residualGain);
      gl.uniform1f(u.uVelocityRange, display.velocityRange);
      gl.uniform2fv(u.uDepthRange, display.depthRange);
      gl.drawElementsInstanced(gl.TRIANGLES, QUADS_PER_INSTANCE * 6, gl.UNSIGNED_SHORT, 0, Math.ceil(this.drawn / QUADS_PER_INSTANCE));
    }
    gl.disable(gl.SCISSOR_TEST);

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.disable(gl.BLEND);
    const u = this.#use('resolve');
    gl.uniform1i(u.uAccumulated, 0);
    gl.uniform3fv(u.uBackground, background);
    gl.bindTexture(gl.TEXTURE_2D, this.textures.accumulated);
    gl.bindVertexArray(this.emptyArray);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    if (panes.length > 1) {
      const thickness = Math.max(1, Math.round(pixelRatio));
      gl.enable(gl.SCISSOR_TEST);
      gl.clearColor(0.93, 0.96, 0.98, 1);
      for (const { from } of panes.slice(1)) {
        gl.scissor(Math.round(from * view.width - thickness / 2), 0, thickness, view.height);
        gl.clear(gl.COLOR_BUFFER_BIT);
      }
      gl.disable(gl.SCISSOR_TEST);
    }

    if (segments?.data.length) {
      gl.enable(gl.BLEND);
      const s = this.#use('segment', view);
      gl.uniform1f(s.uPixelRatio, pixelRatio);
      gl.bindVertexArray(this.segmentArray);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.segmentBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(segments.data), gl.STREAM_DRAW);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, segments.data.length / SEGMENT_FLOATS);
    }
  }
}
