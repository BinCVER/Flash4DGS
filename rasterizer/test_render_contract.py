"""CPU contract tests for batch_render using a small differentiable stand-in."""
import collections, importlib, importlib.util, math, sys, types
from pathlib import Path
from types import SimpleNamespace as NS
import torch

ViewStatistics = collections.namedtuple("ViewStatistics", "screen_norm views radii")


def make_standin():
    mod = types.ModuleType("diff_gaussian_rasterization_batch")
    s = NS(draws=0, diff=False, overflow=0, overflowed=False, draw_calls=0, last=None, calls=[], fail_calls=set())
    mod.MAX_VIEWS, mod._s = 4, s
    def camera_views(cameras, device):
        return [(c.world_view_transform.detach().to(device=device, dtype=torch.float32),
                 c.full_proj_transform.detach().to(device=device, dtype=torch.float32),
                 c.camera_center.detach().to(device=device, dtype=torch.float32),
                 0.0 if getattr(c, "time", None) is None else float(c.time),
                 math.tan(c.FoVx * 0.5), math.tan(c.FoVy * 0.5)) for c in cameras]
    def draw(views, h, w, params, rest, levels, row_ptr, level_cap, duration, box_mult, depth_scale,
             background=(0.0, 0.0, 0.0), smoothing=None, mip_variance=-1.0):
        s.draw_calls += 1; s.calls.append([t for *_, t, _, _ in views])
        s.last = dict(levels=levels.clone(), level_cap=level_cap, row_ptr=row_ptr, rest=rest.clone(), background=background, depth_scale=depth_scale)
        B, P = len(views), params[0].shape[0]
        with torch.inference_mode(False), torch.enable_grad():
            lp = [p.detach().contiguous().clone().requires_grad_(True) for p in params]
            lr = rest.detach().clone().requires_grad_(True)
            active = torch.cat([lr[int(row_ptr[i]) : int(row_ptr[i]) + (0, 3, 8, 15, 31, 47)[min(int(levels[i]), level_cap)]] for i in range(P)])
            v = sum((i + 1) * p.reshape(P, -1).mean() for i, p in enumerate(lp)) + (0.5 * active.mean() if active.numel() else 0.0)
            cam_scale = torch.stack([1.0 + 0.05 * (wv.mean() + fp.mean() + cc.mean() + t) for wv, fp, cc, t, *_ in views]).view(B, 1, 1, 1)
            graph = torch.linspace(0.2, 1.4, 3 * h * w).view(1, 3, h, w) * cam_scale * (1.0 + 0.2 * torch.tanh(0.1 * v)) + torch.tensor(background).view(1, 3, 1, 1)
        s.draws, s.diff, s.graph, s.leaves, s.shape, s.views = s.draws + 1, False, graph, (*lp, lr), (B, h, w, P), views
        fail = s.draw_calls in s.fail_calls; s.fail_calls.discard(s.draw_calls)
        s.overflowed, s.overflow = s.overflow > 0 or fail, max(0, s.overflow - 1)
        out = torch.full_like(graph.detach(), -99.0) if s.overflowed else graph.detach().clone()
        out.draw_number = s.draws
        return out.requires_grad_()
    def _live(img):
        if getattr(img, "draw_number", None) != s.draws or s.diff:
            raise RuntimeError("stale or differentiated draw")
    def backward(img):
        _live(img)
        B, h, w, P = s.shape
        scale = float(max(1, (h * w) >> 8))
        dL_h = (img.grad * scale).to(torch.float16)
        if not torch.isfinite(dL_h).all():
            raise RuntimeError("FP16 gradient overflow")
        raw = torch.autograd.grad(s.graph, s.leaves, torch.where(dL_h == 0, 0.0, img.grad), allow_unused=True)
        grads = [torch.zeros_like(t) if g is None else g.detach().clone() for t, g in zip(s.leaves, raw)]
        sn, vc, rad, idx = torch.zeros(P), torch.zeros(P, dtype=torch.int32), torch.zeros(P, dtype=torch.int32), torch.arange(P)
        for b, (*_, t, _, _) in enumerate(s.views):
            k = int(round(t * 10)); vis = ((k + idx) % 3) != 0
            sn += vis.float() * img.grad[b].abs().sum() * (1.0 + 0.3 * idx.float())
            vc += vis.to(torch.int32); rad = torch.maximum(rad, vis.to(torch.int32) * (1 + ((k * 5 + 3 * idx) % 17)))
        s.diff = True
        return grads[:8], grads[8], ViewStatistics(sn, vc, rad)
    mod.__dict__.update(
        ViewStatistics=ViewStatistics, camera_views=camera_views, draw=draw, backward=backward,
        complete=lambda: not s.overflowed, release=lambda: None,
        drawn=lambda img: (_live(img), torch.ones((s.shape[0], s.shape[3]), dtype=torch.bool))[1],
        count_blended=lambda img, m: (_live(img), torch.full((s.shape[0], s.shape[3]), int(m.sum()), dtype=torch.int32))[1],
    )
    return mod


def make_cam(tone_index=None, with_time=True):
    w = torch.eye(4); w[3, 2] = 4.0
    return NS(world_view_transform=w, full_proj_transform=torch.eye(4), camera_center=torch.zeros(3),
              FoVx=0.8, FoVy=0.6, image_height=8, image_width=8,
              **({"time": 0.25} if with_time else {}), **({} if tone_index is None else {"tone_index": tone_index}))


def make_pc(grad=True):
    p = lambda sh: torch.linspace(-0.3, 0.4, int(torch.tensor(sh).prod())).reshape(sh).requires_grad_(grad)
    return NS(gaussian_dim=4, _xyz=p((4, 3)), _t=p((4, 1)), _scaling=p((4, 3)), _scaling_t=p((4, 1)),
              _rotation=p((4, 4)), _rotation_r=p((4, 4)), _opacity=p((4, 1)), _features_dc=p((4, 1, 3)),
              _features_rest=p((4, 47, 3)), csa_levels=torch.tensor([0, 1, 4, 5]), csa_chain_cap=5,
              active_sh_degree=2, active_sh_degree_t=0, time_duration=(0.0, 1.0), fastgs_mult=1.0, mip_kernel_size=-1.0, mip_filter_3d=False)


def expect(exc, fn, *a, **kw):
    try: fn(*a, **kw)
    except exc: return
    raise AssertionError(f"expected {exc.__name__}")


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    fake = make_standin()
    sys.modules["diff_gaussian_rasterization_batch"] = fake
    sys.modules.pop("batch_render", None)
    br, pipe, bg = importlib.import_module("batch_render"), NS(), torch.zeros(3)
    passed = total = 0

    def check(name):
        def wrap(fn):
            nonlocal passed, total; total += 1
            try: print(f"PASS {name}: {fn()}"); passed += 1
            except Exception as e: print(f"FAIL {name}: {type(e).__name__}: {e}")
        return wrap

    @check("redraw")
    def _():
        cam, pc = make_cam(), make_pc()
        fake._s.overflow, n0 = 2, fake._s.draw_calls
        out = br.render(cam, pc, pipe, bg)
        assert fake._s.draw_calls - n0 == 3 and float(out["render"].min()) > 0
        out["render"].mean().backward()
        fn, fake._s.overflow, n1 = br.freeze(pc, pipe, bg), 2, fake._s.draw_calls
        assert float(fn(cam).min()) > 0 and fake._s.draw_calls - n1 == 3
        for call in (lambda: br.render(cam, pc, pipe, bg), lambda: fn(cam)):
            fake._s.overflow = 5; expect(RuntimeError, call)
        return "render=3 freeze=3 five=RuntimeError"

    @check("stale_backward")
    def _():
        cam, pc = make_cam(), make_pc()
        o1 = br.render(cam, pc, pipe, bg); br.render(cam, pc, pipe, bg); expect(RuntimeError, o1["render"].mean().backward)
        o2 = br.render(cam, pc, pipe, bg); br.freeze(pc, pipe, bg)(cam); expect(RuntimeError, o2["render"].mean().backward)
        loss = br.render(cam, pc, pipe, bg)["render"].mean(); loss.backward(retain_graph=True); expect(RuntimeError, loss.backward)
        return "after_render/freeze/double=RuntimeError"

    @check("loss_scales")
    def _():
        cam, w, names = make_cam(), torch.linspace(-1.0, 1.3, 192).view(3, 8, 8), br.PARAMETERS + ("_features_rest",)
        ref_pc = make_pc(); (br.render(cam, ref_pc, pipe, bg)["render"] * w).mean().backward()
        ref, worst = {n: getattr(ref_pc, n).grad.clone() for n in names}, 0.0
        for s in (1e-12, 1e-6, 1.0, 1e6, 1e12):
            pc, pc2 = make_pc(), make_pc()
            (s * (br.render(cam, pc, pipe, bg)["render"] * w).mean()).backward()
            worst = max(worst, *(float((getattr(pc, n).grad - ref[n] * s).abs().max() / (ref[n] * s).abs().max()) for n in names))
            (gr,) = torch.autograd.grad(s * (br.render(cam, pc2, pipe, bg)["render"] * w).mean(), (pc2._features_rest,))
            worst = max(worst, float((gr - ref["_features_rest"] * s).abs().max() / (ref["_features_rest"] * s).abs().max()))
        assert worst < 1e-2
        return f"1e-12..1e12 worst_rel={worst:.2e}"

    @check("levels_and_caps")
    def _():
        cam, pc = make_cam(), make_pc()
        br.render(cam, pc, pipe, bg, csa_probe_next_band=True)
        assert fake._s.last["levels"].tolist() == [1, 2, 5, 5] and fake._s.last["level_cap"] == 5
        pc.csa_units = torch.tensor([0]); br.render(cam, pc, pipe, bg, csa_probe_next_band=True)
        assert fake._s.last["levels"].tolist() == [5, 5, 5, 5] and fake._s.last["level_cap"] == 5
        del pc.csa_units, pc.csa_levels; pc.csa_chain_cap = 4; br.render(cam, pc, pipe, bg)
        assert fake._s.last["levels"].tolist() == [4, 4, 4, 4] and fake._s.last["level_cap"] == 2
        c = NS(rows=torch.ones(6, 3, requires_grad=True), levels=torch.tensor([0, 1, 1, 0], dtype=torch.uint8), row_ptr=torch.tensor([0, 0, 3, 6, 6], dtype=torch.int32))
        br.render(cam, pc, pipe, bg, compact_sh=c)["render"].mean().backward()
        assert fake._s.last["levels"].tolist() == [0, 1, 1, 0] and fake._s.last["level_cap"] == 2 and fake._s.last["row_ptr"] is c.row_ptr and c.rows.grad is not None
        return "probe=[1,2,5,5] units=[5]*4 missing=[4]*4 compact=ok"

    @check("row_ptr")
    def _():
        cam, pc = make_cam(with_time=False), make_pc(grad=False)
        br.render(cam, pc, pipe, bg); rp1 = fake._s.last["row_ptr"]
        br.render(cam, pc, pipe, bg); assert fake._s.last["row_ptr"] is rp1
        return "row_ptr_same=True"

    @check("background")
    def _():
        cam, pc = make_cam(), make_pc(grad=False)
        seen = lambda colour: (br.render(cam, pc, pipe, colour), [round(v, 4) for v in fake._s.last["background"]])[1]
        one, two = torch.tensor([0.1, 0.2, 0.3]), torch.tensor([0.4, 0.5, 0.6])
        assert seen(one) == seen(one) == [0.1, 0.2, 0.3] and seen(two) == [0.4, 0.5, 0.6] and seen(one) == [0.1, 0.2, 0.3]
        one.fill_(0.7); assert seen(one) == [0.7] * 3, "a change in place was not noticed"
        one[1] = 0.0; assert seen(one) == [0.7, 0.0, 0.7]
        with torch.inference_mode():
            made = torch.tensor([0.1, 0.2, 0.3]); assert seen(made) == [0.1, 0.2, 0.3]
            made.fill_(0.9); assert seen(made) == [0.9] * 3
        fn = br.freeze(pc, pipe, two); fn(cam); assert [round(v, 4) for v in fake._s.last["background"]] == [0.4, 0.5, 0.6]
        return "kept while it is the same, read again after a change"

    @check("camera_views")
    def _():
        folder = Path(__file__).resolve().parent / "diff_gaussian_rasterization_batch"
        spec = importlib.util.spec_from_file_location("views_package", folder / "__init__.py", submodule_search_locations=[str(folder)])
        sys.modules["views_package._C"] = NS(MAX_VIEWS=4, complete=None, release=None)
        package = sys.modules["views_package"] = importlib.util.module_from_spec(spec); spec.loader.exec_module(package)
        dev = torch.device("cpu")
        assert package.camera_views([], dev) == []
        for dtype in (torch.float32, torch.float64):
            cams = [NS(world_view_transform=torch.randn(4, 4, dtype=dtype, requires_grad=(i == 0)).T,
                       full_proj_transform=torch.randn(4, 4, dtype=dtype).T,
                       camera_center=torch.randn(6, dtype=dtype)[::2],
                       FoVx=0.6 + 0.1 * i, FoVy=0.5 + 0.1 * i, image_width=80 + i, image_height=60 + i,
                       **({} if i == 1 else {"time": None if i == 2 else 0.3 + i})) for i in range(5)]
            snap = [dict(vars(c)) for c in cams]
            views = package.camera_views(cams, dev)
            assert isinstance(views, list) and len(views) == 5
            for i, (c, before, (wv, fp, cc, t, tx, ty)) in enumerate(zip(cams, snap, views)):
                assert vars(c).keys() == before.keys() and all(vars(c)[k] is before[k] for k in before)
                assert wv.dtype == fp.dtype == cc.dtype == torch.float32 and wv.device == fp.device == cc.device == dev
                assert not wv.requires_grad and not fp.requires_grad and not cc.requires_grad
                assert torch.equal(wv, c.world_view_transform.float()) and torch.equal(fp, c.full_proj_transform.float()) and torch.equal(cc, c.camera_center.float())
                assert type(t) is float and t == (0.0 if i in (1, 2) else float(c.time))
                assert tx == math.tan(c.FoVx * 0.5) and ty == math.tan(c.FoVy * 0.5)
                if dtype is torch.float32:
                    assert wv.data_ptr() == c.world_view_transform.data_ptr() and wv.stride() == c.world_view_transform.stride() == (1, 4)
                    assert fp.data_ptr() == c.full_proj_transform.data_ptr() and fp.stride() == c.full_proj_transform.stride() == (1, 4)
                    assert cc.data_ptr() == c.camera_center.data_ptr() and cc.stride() == c.camera_center.stride() == (2,)
        cam, pc = make_cam(), make_pc(grad=False)
        before = dict(vars(cam))
        fn = br.freeze(pc, pipe, bg)
        img0 = fn(cam)
        assert vars(cam).keys() == before.keys() and all(vars(cam)[k] is before[k] for k in before)
        cam.world_view_transform.add_(1.0); img1 = fn(cam); assert float((img1 - img0).abs().min()) > 1e-3
        cam.full_proj_transform.add_(1.0); img2 = fn(cam); assert float((img2 - img1).abs().min()) > 1e-3
        cam.camera_center.add_(1.0); img3 = fn(cam); assert float((img3 - img2).abs().min()) > 1e-3
        br.render(cam, pc, pipe, bg)
        assert vars(cam).keys() == before.keys() and all(vars(cam)[k] is before[k] for k in before)
        return "values/float64/time/no-copy-strides/untouched-cam/in-place-freeze=ok"

    @check("depth_scale")
    def _():
        for draw in (lambda pc: br.render(make_cam(), pc, pipe, bg), lambda pc: br.freeze(pc, pipe, bg)(make_cam())):
            pc = make_pc(grad=False); draw(pc)
            want = float((pc._xyz[:, 2] + 4.0).median())        # the camera stands 4 in front of the origin
            assert abs(fake._s.last["depth_scale"] - want) < 1e-5 and pc.batch_depth_scale == fake._s.last["depth_scale"]
        return f"the median depth, {want:.2f}"

    @check("tone_and_clamp")
    def _():
        pc, gain = make_pc(), torch.tensor([[0.25, -0.15, 0.3]], requires_grad=True)
        raw = br.render(make_cam(), pc, pipe, bg, clamp_output=None)["render"].detach()
        clamped = br.render(make_cam(), pc, pipe, bg, clamp_output=True)["render"].detach()
        assert float(raw.max()) > 1.0 and torch.equal(raw, br.render(make_cam(), pc, pipe, bg, clamp_output=False)["render"].detach()) and torch.equal(clamped, raw.clamp(0.0, 1.0))
        pc.camera_tone = NS(gain=gain)
        t0 = br.render(make_cam(tone_index=0), pc, pipe, bg)["render"]
        assert float((t0 - raw * torch.exp(gain.detach()[0])[:, None, None]).abs().max()) < 1e-6
        t0.mean().backward(); assert gain.grad is not None and float(gain.grad.abs().min()) > 0
        assert torch.equal(br.render(make_cam(tone_index=-1), pc, pipe, bg)["render"].detach(), raw) and torch.equal(br.render(make_cam(), pc, pipe, bg)["render"].detach(), raw)
        assert float((br.freeze(pc, pipe, bg)(make_cam(tone_index=0)) - t0.detach()).abs().max()) < 1e-6
        return f"raw_max={float(raw.max()):.2f} clamped={float(clamped.max()):.2f} tone=ok"

    @check("errors")
    def _():
        cam, pc = make_cam(), make_pc(grad=False)
        for kw in (dict(use_trained_exp=True), dict(extra=True), dict(extra=0)):
            expect(ValueError, br.render, cam, pc, pipe, bg, **kw)
        br.render(cam, pc, pipe, bg, extra=False, other=None)
        pc.gaussian_dim = 3
        expect(ValueError, br.render, cam, pc, pipe, bg); expect(ValueError, br.freeze, pc, pipe, bg)
        return "use_trained_exp/unsupported/3D=ValueError"

    @check("packed_storage")
    def _():
        cam, pc = make_cam(), make_pc()
        pc.csa_storage, pc._features_rest = "packed", torch.empty(0)
        pc.csa_levels = torch.tensor([0, 1, 2, 0], dtype=torch.uint8)
        pc._sh_row_ptr = torch.tensor([0, 0, 3, 11, 11], dtype=torch.int64)
        pc._sh_packed = torch.nn.Parameter(torch.linspace(-0.2, 0.3, 33).view(11, 3))
        br.render(cam, pc, pipe, bg)["render"].mean().backward()
        rp1 = fake._s.last["row_ptr"]
        assert fake._s.last["levels"].tolist() == [0, 1, 2, 0] and fake._s.last["level_cap"] == 2
        assert rp1.dtype == torch.int32 and rp1.tolist() == [0, 0, 3, 11, 11] and float(pc._sh_packed.grad.abs().max()) > 0
        br.render(cam, pc, pipe, bg); assert fake._s.last["row_ptr"] is rp1
        pc._sh_row_ptr = torch.tensor([0, 0, 3, 11, 11], dtype=torch.int64)
        br.render(cam, pc, pipe, bg); rp2 = fake._s.last["row_ptr"]
        assert rp2 is not rp1 and rp2.dtype == torch.int32
        img = br.freeze(pc, pipe, bg)(cam); assert not img.requires_grad and fake._s.last["row_ptr"] is rp2
        expect(ValueError, br.render, cam, pc, pipe, bg, csa_probe_next_band=True)
        pc._csa_probe_packed = torch.ones(14, 3, requires_grad=True)
        pc._csa_probe_levels = torch.tensor([1, 2, 1, 0], dtype=torch.int32)
        pc._csa_probe_row_ptr = torch.tensor([0, 3, 11, 14, 14], dtype=torch.int64)
        br.render(cam, pc, pipe, bg)["render"].mean().backward()
        assert fake._s.last["levels"].tolist() == [1, 2, 1, 0] and fake._s.last["levels"].dtype == torch.uint8 and fake._s.last["level_cap"] == 2
        assert fake._s.last["row_ptr"].tolist() == [0, 3, 11, 14, 14] and float(pc._csa_probe_packed.grad.abs().max()) > 0
        pc._csa_probe_rest = torch.zeros(4, 47, 3)
        expect(ValueError, br.render, cam, pc, pipe, bg)
        br.render(cam, pc, pipe, bg, override_color=torch.ones(4, 3)); assert fake._s.last["level_cap"] == 0
        c = NS(rows=torch.ones(3, 3), levels=torch.tensor([0, 1, 0, 0], dtype=torch.uint8), row_ptr=torch.tensor([0, 0, 3, 3, 3], dtype=torch.int32))
        br.render(cam, pc, pipe, bg, compact_sh=c); assert fake._s.last["row_ptr"] is c.row_ptr
        dense = make_pc(grad=False); dense.csa_levels = torch.tensor([0, 1, 2, 5], dtype=torch.uint8)
        want_rows = torch.cat([dense._features_rest[1, :3], dense._features_rest[2, :8], dense._features_rest[3, :8]])
        fn_dense = br.freeze(dense, pipe, bg); img_d0 = fn_dense(cam)
        assert fake._s.last["levels"].tolist() == [0, 1, 2, 2] and fake._s.last["levels"].dtype == torch.uint8
        assert fake._s.last["row_ptr"].dtype == torch.int32 and fake._s.last["row_ptr"].tolist() == [0, 0, 3, 11, 19]
        assert torch.equal(fake._s.last["rest"], want_rows) and dense.csa_levels.tolist() == [0, 1, 2, 5]
        dense._features_rest.fill_(99.0)
        assert torch.equal(fn_dense(cam), img_d0) and torch.equal(fake._s.last["rest"], want_rows)
        return "packed_grad=ok int32_cached/replaced=ok probe_rows=ok freeze_pack=ok errors=ValueError"

    ssim_mod = types.ModuleType("fused_ssim")
    ssim_mod.fused_ssim = lambda a, b: ((2 * a.mean((-2, -1)) * b.mean((-2, -1)) + 0.01) / (a.mean((-2, -1)) ** 2 + b.mean((-2, -1)) ** 2 + ((a - b) ** 2).mean((-2, -1)) + 0.01)).mean()
    sys.modules["fused_ssim"] = ssim_mod; sys.modules.pop("batch_step", None)
    bs, rel = importlib.import_module("batch_step"), lambda a, b: float((a - b).abs().max() / b.abs().max().clamp_min(1e-12))

    def step_cams(n, u8=True):
        cams = []
        for i in range(n):
            w = torch.eye(4); w[3, 2], w[0, 1] = 4.0 + 0.3 * i, 0.1 * i
            raw = ((torch.arange(192) * (i + 3) + 17 * i) % 256).to(torch.uint8).view(3, 8, 8)
            cams.append(NS(world_view_transform=w, full_proj_transform=torch.eye(4) + 0.02 * i, camera_center=torch.tensor([0.2 * i, -0.1 * i, 0.05 * i]), FoVx=0.8, FoVy=0.6, image_height=8, image_width=8, time=0.1 * (i + 1), tone_index=i % 3, image_name=f"cam_{i}", alpha_mask=None, _gt_u8=raw if u8 else None, original_image=raw.float() / 255.0))
        return cams

    def ref_step(pc, cams, compact, lam=0.2):
        params = [getattr(pc, k) for k in br.PARAMETERS]; rows, levels, rptr, cap = br.sh_rows(pc, params[0].shape[0], params[0].device, compact_sh=compact)
        tone, n, tl1, tloss = getattr(pc, "camera_tone", None), len(cams), torch.zeros(()), torch.zeros(())
        gs_s, r_s, t_s = [torch.zeros_like(p) for p in params], torch.zeros_like(rows), (None if tone is None else torch.zeros_like(tone.gain))
        sn, vc, rad = torch.zeros(4), torch.zeros(4, dtype=torch.int32), torch.zeros(4, dtype=torch.int32)
        for c in cams:
            if tone is not None: tone.gain.grad = None
            img = fake.draw(fake.camera_views([c], params[0].device), 8, 8, params, rows, levels, rptr, cap, 1.0, 1.0, 4.0, tuple(bg.tolist()))
            shown = img if tone is None else img * torch.exp(tone.gain[[c.tone_index]])[:, :, None, None]
            mask = getattr(c, "alpha_mask", None)
            if mask is not None: shown = shown * mask.to(device=shown.device, dtype=torch.float32).unsqueeze(0)
            photo = (c._gt_u8.float() / 255.0 if c._gt_u8 is not None else c.original_image).unsqueeze(0)
            l1 = (shown - photo).abs().mean(); loss = ((1.0 - lam) * l1 + lam * (1.0 - ssim_mod.fused_ssim(shown, photo))) / n
            loss.backward(); gs, r, st = fake.backward(img)
            tl1, tloss, r_s, gs_s = tl1 + l1.detach() / n, tloss + loss.detach(), r_s + r, [a + b for a, b in zip(gs_s, gs)]
            if tone is not None: t_s = t_s + tone.gain.grad
            sn, vc, rad = sn + st.screen_norm, vc + st.views, torch.maximum(rad, st.radii)
        return tl1, tloss / n, gs_s, r_s, t_s, ViewStatistics(sn, vc, rad)

    @check("batch_step_parts")
    def _():
        mk_comp = lambda: NS(rows=torch.linspace(-0.2, 0.3, 42).view(14, 3), levels=torch.tensor([0, 1, 2, 1], dtype=torch.uint8), row_ptr=torch.tensor([0, 0, 3, 11, 14], dtype=torch.int32))
        def mk_pc():
            p = make_pc(); p._xyz = torch.nn.Parameter(p._xyz.detach().T.contiguous().T)
            p.camera_tone = NS(gain=torch.tensor([[0.1, -0.05, 0.08], [-0.04, 0.06, -0.02], [0.03, 0.02, -0.07]], requires_grad=True)); return p
        worst = 0.0
        for n in (1, 3, 4, 5, 8, 9):
            cams, pc, comp = step_cams(n), mk_pc(), mk_comp(); r_l1, r_loss, r_gs, r_sh, r_tone, r_st = ref_step(mk_pc(), cams, mk_comp())
            fake._s.calls.clear(); l1, loss, st = bs.BatchStep(pc, cams, bg, 0.2)(pc, cams, comp)
            assert fake._s.calls == [[c.time for c in cams[j:j + 4]] for j in range(0, n, 4)] and pc._xyz.grad.stride() == pc._xyz.stride()
            worst = max(worst, rel(l1, r_l1), rel(loss, r_loss), rel(comp.rows.grad, r_sh), rel(pc.camera_tone.gain.grad, r_tone), rel(st.screen_norm, r_st.screen_norm), *(rel(getattr(pc, k).grad, g) for k, g in zip(br.PARAMETERS, r_gs)))
            assert torch.equal(st.views, r_st.views) and torch.equal(st.radii, r_st.radii)
        cams, pc, comp = step_cams(9), mk_pc(), mk_comp(); prev_xyz, prev_tone = torch.full_like(pc._xyz, 0.25), torch.full_like(pc.camera_tone.gain, -0.15)
        pc._xyz.grad, pc.camera_tone.gain.grad = prev_xyz.clone(), prev_tone.clone(); step = bs.BatchStep(pc, cams, bg, 0.2)
        fake._s.calls.clear(); fake._s.fail_calls = {fake._s.draw_calls + 2}; l1, loss, st = step(pc, cams, comp); ts = [c.time for c in cams]
        assert step.redrawn == 1 and fake._s.calls == [ts[0:4], ts[4:8], ts[4:8], ts[8:9]] and pc._xyz.grad.stride() == pc._xyz.stride()
        worst = max(worst, rel(l1, r_l1), rel(loss, r_loss), rel(comp.rows.grad, r_sh), rel(pc._xyz.grad - prev_xyz, r_gs[0]), rel(pc.camera_tone.gain.grad - prev_tone, r_tone), rel(st.screen_norm, r_st.screen_norm), *(rel(getattr(pc, k).grad, g) for k, g in zip(br.PARAMETERS[1:], r_gs[1:])))
        assert worst < 1e-5 and torch.equal(st.views, r_st.views) and torch.equal(st.radii, r_st.radii)
        return f"n=1,3,4,5,8,9+retry worst_rel={worst:.2e}"

    @check("batch_step_sh_photos_errors")
    def _():
        cams_u, cams_f, pc_d, pc_f = step_cams(5, True), step_cams(5, False), make_pc(), make_pc()
        _, _, _, r_sh_d, _, r_st_d = ref_step(make_pc(), cams_u, None); prev_d = torch.full_like(pc_d._features_rest, 0.12); pc_d._features_rest.grad = prev_d.clone()
        l1_u, loss_u, st_u = bs.BatchStep(pc_d, cams_u, bg, 0.2)(pc_d, cams_u, None); l1_f, loss_f, st_f = bs.BatchStep(pc_f, cams_f, bg, 0.2)(pc_f, cams_f, None)
        assert rel(pc_d._features_rest.grad - prev_d, r_sh_d.reshape(pc_d._features_rest.shape)) < 1e-4 and rel(pc_f._features_rest.grad, r_sh_d.reshape(pc_f._features_rest.shape)) < 1e-5
        assert torch.equal(l1_u, l1_f) and torch.equal(loss_u, loss_f) and torch.equal(st_u.screen_norm, st_f.screen_norm) and torch.equal(st_u.views, r_st_d.views)
        def mk_packed():
            p = make_pc(); p.csa_storage, p._features_rest, p.csa_levels = "packed", torch.empty(0), torch.tensor([0, 1, 2, 0], dtype=torch.uint8)
            p._sh_row_ptr, p._sh_packed = torch.tensor([0, 0, 3, 11, 11], dtype=torch.int64), torch.nn.Parameter(torch.linspace(-0.2, 0.3, 33).view(11, 3)); return p
        _, _, _, r_sh_p, _, _ = ref_step(mk_packed(), cams_u, None); pc_p = mk_packed(); prev_p = torch.full_like(pc_p._sh_packed, -0.07); pc_p._sh_packed.grad = prev_p.clone()
        bs.BatchStep(pc_p, cams_u, bg, 0.2)(pc_p, cams_u, None); assert rel(pc_p._sh_packed.grad - prev_p, r_sh_p) < 1e-4
        bad_size = step_cams(2); bad_size[1].image_height, bad_size[1].image_width, bad_size[1].image_name = 10, 12, "odd_cam"
        try: bs.BatchStep(make_pc(), bad_size, bg, 0.2); raise AssertionError("expected ValueError for odd_cam")
        except ValueError as e: assert "10x12" in str(e) and "odd_cam" in str(e), str(e)
        return "dense/packed/prev_grad/float_eq_u8/size_error=ok"

    @check("batch_step_masks")
    def _():
        class MaskCam(NS):
            @property
            def alpha_mask(self):
                self._reads[0] += 1; return None if self._mask is None else self._mask.clone()
        def mk_tone_pc():
            p = make_pc(); p.camera_tone = NS(gain=torch.tensor([[0.1, -0.05, 0.08], [-0.04, 0.06, -0.02], [0.03, 0.02, -0.07]], requires_grad=True)); return p
        cams_m = [MaskCam(**{k: v for k, v in vars(c).items() if k != "alpha_mask"}, _reads=[0],
                          _mask=None if i == 3 else torch.linspace(0.1, 0.9, 64, dtype=torch.float64 if i == 0 else torch.float32).view(1, 8, 8) * (0.6 + 0.1 * i))
                  for i, c in enumerate(step_cams(5, False))]
        r_l1, r_loss, r_gs, r_sh, r_tone, r_st = ref_step(mk_tone_pc(), cams_m, None)
        for c in cams_m: c._reads[0] = 0
        pc_m = mk_tone_pc(); step = bs.BatchStep(pc_m, cams_m, bg, 0.2)
        assert [c._reads[0] for c in cams_m] == [0] * 5
        fake._s.fail_calls = {fake._s.draw_calls + 1}; l1, loss, st = step(pc_m, cams_m, None)
        assert step.redrawn == 1 and [c._reads[0] for c in cams_m] == [1] * 5
        worst = max(rel(l1, r_l1), rel(loss, r_loss), rel(pc_m._features_rest.grad, r_sh.reshape(pc_m._features_rest.shape)), rel(pc_m.camera_tone.gain.grad, r_tone), rel(st.screen_norm, r_st.screen_norm), *(rel(getattr(pc_m, k).grad, g) for k, g in zip(br.PARAMETERS, r_gs)))
        assert worst < 1e-5 and torch.equal(st.views, r_st.views) and torch.equal(st.radii, r_st.radii)
        c0, c1, p0, p1 = step_cams(5, False), step_cams(5, False), mk_tone_pc(), mk_tone_pc()
        for c in c1: c.alpha_mask = torch.ones(1, 8, 8)
        o0, o1 = bs.BatchStep(p0, c0, bg, 0.2)(p0, c0, None), bs.BatchStep(p1, c1, bg, 0.2)(p1, c1, None)
        assert torch.equal(o0[0], o1[0]) and torch.equal(o0[1], o1[1]) and torch.equal(o0[2].screen_norm, o1[2].screen_norm) and torch.equal(p0._features_rest.grad, p1._features_rest.grad) and torch.equal(p0.camera_tone.gain.grad, p1.camera_tone.gain.grad) and all(torch.equal(getattr(p0, k).grad, getattr(p1, k).grad) for k in br.PARAMETERS)
        return f"masked_5v+retry_reads=1+ones_eq_none worst_rel={worst:.2e}"

    @check("band_gate")
    def _():
        Gated = type("Gated", (NS,), {"get_features_rest": property(lambda self: self._features_rest * self.band_gate())})
        band_idx = torch.tensor([0] * 3 + [1] * 5 + [2] * 39)
        def mk():
            p, lg, n = make_pc(), torch.linspace(-0.4, 0.5, 12).view(4, 3).requires_grad_(True), [0]; p.active_sh_degree = 3
            def gate(): n[0] += 1; return torch.sigmoid(lg)[:, band_idx].unsqueeze(-1)
            return Gated(**vars(p), band_gate=gate), lg, n
        pc_g, log_g, n_g = mk(); ref_r, ref_l, _ = mk(); prod = ref_r._features_rest * torch.sigmoid(ref_l)[:, band_idx].unsqueeze(-1)
        ref_pc = make_pc(); ref_pc.active_sh_degree, ref_pc._features_rest = 3, prod.detach().clone().requires_grad_(True)
        cam, w = make_cam(), torch.linspace(-0.5, 1.2, 192).view(3, 8, 8)
        out_g = br.render(cam, pc_g, pipe, bg)["render"]; (out_g * w).mean().backward()
        out_r = br.render(cam, ref_pc, pipe, bg)["render"]; (out_r * w).mean().backward()
        fn_g = br.freeze(pc_g, pipe, bg); assert torch.equal(out_g.detach(), out_r.detach()) and torch.equal(fn_g(cam), out_r.detach()) and torch.equal(fn_g(cam), out_r.detach()) and n_g[0] == 2
        wr_r, wl_r = torch.autograd.grad(prod, (ref_r._features_rest, ref_l), ref_pc._features_rest.grad, retain_graph=True)
        assert rel(pc_g._features_rest.grad, wr_r) < 1e-5 and rel(log_g.grad, wl_r) < 1e-5 and float(log_g.grad[2:].abs().min()) > 0
        pc_s, log_s, n_s = mk(); cams = step_cams(5, False)
        prev_r, prev_l = torch.full_like(pc_s._features_rest, 0.005), torch.full_like(log_s, -0.005)
        pc_s._features_rest.grad, log_s.grad = prev_r.clone(), prev_l.clone()
        r_l1, r_loss, _, r_sh, _, _ = ref_step(ref_pc, cams, None); l1, loss, _ = bs.BatchStep(pc_s, cams, bg, 0.2)(pc_s, cams, None)
        wr_s, wl_s = torch.autograd.grad(prod, (ref_r._features_rest, ref_l), r_sh.reshape(4, 47, 3))
        assert n_s[0] == 1 and rel(l1, r_l1) < 1e-5 and rel(loss, r_loss) < 1e-5 and rel(pc_s._features_rest.grad - prev_r, wr_s) < 1e-4 and rel(log_s.grad - prev_l, wl_s) < 1e-4
        return "render/freeze/step_5v/logits_grad/prev_grad=ok"

    @check("step_helpers")
    def _():
        class M:
            get_opacity, inverse_opacity_activation = property(lambda self: torch.sigmoid(self._opacity)), staticmethod(lambda x: torch.log(x / (1.0 - x)))
            def __init__(self):
                self._t, self._opacity = torch.zeros(6, 1), torch.nn.Parameter(torch.tensor([[-20.0], [-20.0], [0.0], [1.0], [2.0], [-1.0]]))
                self._t.grad, self.max_radii2D = torch.tensor([[-0.5], [0.3], [-0.4], [0.7], [0.2], [-0.6]]), torch.tensor([4.0, 5.0, 2.0, 1.0, 8.0, 3.0])
                self.xyz_gradient_accum, self.t_gradient_accum, self.denom = torch.full((6, 1), 0.1), torch.full((6, 1), -0.2), torch.full((6, 1), 2.0)
        g, r, stats = M(), M(), ViewStatistics(torch.tensor([0.2, 0.4, 0.6, 0.8, 1.0, 1.2]), torch.tensor([0, 1, 2, 0, 5, 3], dtype=torch.int32), torch.tensor([9, 3, 7, 11, 2, 5], dtype=torch.int32))
        seen, radii, sg, tg = bs.step_gradients(g, stats, 5); w_seen, w_sg, w_tg = stats.views > 0, stats.screen_norm.clone(), r._t.grad[:, 0].clone()
        w_sg[w_seen], w_tg[w_seen] = w_sg[w_seen] * 5 / stats.views[w_seen], w_tg[w_seen] * 5 / stats.views[w_seen]
        assert not any(t.requires_grad for t in (seen, radii, sg, tg)) and torch.equal(seen, w_seen) and torch.equal(radii, stats.radii) and torch.allclose(sg, w_sg.unsqueeze(1)) and torch.allclose(tg, w_tg.unsqueeze(1))
        bs.add_densification_stats(g, seen, radii, sg, tg); r.max_radii2D[w_seen] = torch.max(r.max_radii2D[w_seen], radii[w_seen].to(r.max_radii2D.dtype))
        r.xyz_gradient_accum[w_seen] += sg[w_seen]; r.t_gradient_accum[w_seen] += tg[w_seen]; r.denom[w_seen] += 1
        assert all(torch.equal(getattr(g, k), getattr(r, k)) for k in ("max_radii2D", "xyz_gradient_accum", "t_gradient_accum", "denom"))
        op_ref, ptr = g._opacity, g._opacity.data_ptr(); bs.decay_opacity(g, seen, 0.8)
        r._opacity.data[w_seen] = r.inverse_opacity_activation(torch.clamp_min(r.get_opacity[w_seen] * 0.8, 1e-6))
        assert g._opacity is op_ref and g._opacity.data_ptr() == ptr and torch.allclose(g._opacity.data, r._opacity.data)
        return "step_gradients/add_densification_stats/decay_opacity=ok"

    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
