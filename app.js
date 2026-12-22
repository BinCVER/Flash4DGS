/* Flash4DGS Project Page Controller — WorldRender Editorial Interactions */
(() => {
  const PLAY_SVG = '<polygon points="7,5 19,12 7,19"/>';
  const PAUSE_SVG = '<rect x="6" y="5" width="4" height="14"/><rect x="14" y="5" width="4" height="14"/>';

  function fmtTime(sec) {
    if (!Number.isFinite(sec) || sec < 0) return "0:00";
    const s = Math.floor(sec);
    const m = Math.floor(s / 60);
    return `${m}:${String(s % 60).padStart(2, "0")}`;
  }

  /* ==================== 1. HERO SHOWCASE REEL (.tz) ==================== */
  const HERO_ORDER = ["coffee_martini", "flame_salmon", "Theater", "Fabien", "Birthday", "Train", "trimming"];
  const heroTz = document.getElementById("heroTz");
  const heroVideo = document.getElementById("heroVideo");
  const heroCover = document.getElementById("heroCover");
  const heroPlayBtn = document.getElementById("heroPlayBtn");
  const heroPlayIcon = document.getElementById("heroPlayIcon");
  const heroScrub = document.getElementById("heroScrub");
  const heroFill = document.getElementById("heroFill");
  const heroTime = document.getElementById("heroTime");
  const heroBtns = Array.from(document.querySelectorAll("[data-hero-scene]"));
  let heroIdx = 0;

  function updateHeroProgress() {
    if (!heroVideo) return;
    const dur = heroVideo.duration || 0;
    const cur = heroVideo.currentTime || 0;
    if (heroFill && dur > 0) heroFill.style.width = `${(cur / dur) * 100}%`;
    if (heroTime) heroTime.textContent = `${fmtTime(cur)} / ${fmtTime(dur)}`;
  }

  function loadHeroScene(scene, autoplay) {
    const idx = HERO_ORDER.indexOf(scene);
    if (idx >= 0) heroIdx = idx;
    heroBtns.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.heroScene === scene)));
    if (!heroVideo) return;
    heroVideo.poster = `assets/img/posters/${scene}.jpg`;
    heroVideo.src = `assets/video/${scene}.mp4`;
    if (autoplay) {
      heroTz?.classList.add("playing");
      heroVideo.play().catch(() => {});
    }
  }

  if (heroCover && heroVideo) {
    const startHero = () => {
      heroTz.classList.add("playing");
      heroVideo.play().catch(() => {});
    };
    heroCover.addEventListener("click", startHero);
    heroCover.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        startHero();
      }
    });
    heroVideo.addEventListener("click", () => {
      if (heroVideo.paused) heroVideo.play().catch(() => {});
      else heroVideo.pause();
    });
    heroVideo.addEventListener("timeupdate", updateHeroProgress);
    heroVideo.addEventListener("loadedmetadata", updateHeroProgress);
    heroVideo.addEventListener("play", () => { if (heroPlayIcon) heroPlayIcon.innerHTML = PAUSE_SVG; });
    heroVideo.addEventListener("pause", () => { if (heroPlayIcon) heroPlayIcon.innerHTML = PLAY_SVG; });
    heroVideo.addEventListener("ended", () => {
      heroIdx = (heroIdx + 1) % HERO_ORDER.length;
      loadHeroScene(HERO_ORDER[heroIdx], true);
    });
  }

  if (heroPlayBtn && heroVideo) {
    heroPlayBtn.addEventListener("click", () => {
      heroTz?.classList.add("playing");
      if (heroVideo.paused) heroVideo.play().catch(() => {});
      else heroVideo.pause();
    });
  }

  if (heroScrub && heroVideo) {
    heroScrub.addEventListener("click", (e) => {
      const rect = heroScrub.getBoundingClientRect();
      const frac = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
      if (heroVideo.duration) {
        heroVideo.currentTime = frac * heroVideo.duration;
        updateHeroProgress();
      }
    });
  }

  heroBtns.forEach((btn) => {
    btn.addEventListener("click", () => loadHeroScene(btn.dataset.heroScene, true));
  });

  /* ==================== 2. INTERACTIVE SPLIT | LENS VIEWPOINTS ==================== */
  const SPLIT_CASES = {
    coffee_martini: {
      title: "coffee_martini",
      sub: "Neural 3D Video · 1352×1014 · 300-frame orbit",
      aspect: "4 / 3",
      baseSrc: "assets/video/split/coffee_martini_uniform.mp4",
      oursSrc: "assets/video/split/coffee_martini_ours.mp4",
      chipLeft: "Uniform 4DSH (7k) · 369 FPS · 370 MB",
      chipRight: "Flash4DGS (7k) · 1,671 FPS · 81 MB",
      kpiFps: "4.5×",
      kpiFpsSub: "1,671 vs. 369 FPS",
      kpiSize: "4.6×",
      kpiSizeSub: "81 vs. 370 MB",
      note: "Sharp specular reflections on glass bottles and liquid surfaces without view-specific color streaking, activating only 7.0% of non-DC rows."
    },
    flame_salmon: {
      title: "flame_salmon",
      sub: "Neural 3D Video · 1352×1014 · 300-frame orbit",
      aspect: "4 / 3",
      baseSrc: "assets/video/split/flame_salmon_uniform.mp4",
      oursSrc: "assets/video/split/flame_salmon_ours.mp4",
      chipLeft: "Uniform 4DSH (7k) · 367 FPS · 381 MB",
      chipRight: "Flash4DGS (7k) · 1,692 FPS · 90 MB",
      kpiFps: "4.6×",
      kpiFpsSub: "1,692 vs. 367 FPS",
      kpiSize: "4.2×",
      kpiSizeSub: "90 vs. 381 MB",
      note: "Keeps background window mullions sharp and the dynamic torch flame whole without view-specific overfitting, activating only 7.3% of non-DC rows."
    },
    Theater: {
      title: "Theater",
      sub: "Technicolor Light-Field · 2048×1088 · 150-step rig path",
      aspect: "1440 / 766",
      baseSrc: "assets/video/split/Theater_uniform.mp4",
      oursSrc: "assets/video/split/Theater_ours.mp4",
      chipLeft: "Uniform 4DSH (15k) · 254 FPS",
      chipRight: "Flash4DGS (20k) · 892 FPS",
      kpiFps: "3.5×",
      kpiFpsSub: "892 vs. 254 FPS",
      kpiSize: "+1.20 dB",
      kpiSizeSub: "33.16 vs. 31.96 dB",
      note: "Preserves distinct puppet teeth and crisp high-contrast edges across fast motion where Uniform 4DSH and prior baselines blur moving boundaries."
    },
    trimming: {
      title: "trimming",
      sub: "MeetRoom · 1280×720 · 300-frame novel-view orbit",
      aspect: "16 / 9",
      baseSrc: "assets/video/split/trimming_uniform.mp4",
      oursSrc: "assets/video/split/trimming_ours.mp4",
      chipLeft: "Uniform 4DSH (7k) · 558 FPS · 203 MB",
      chipRight: "Flash4DGS (7k) · 2,469 FPS · 36 MB",
      kpiFps: "4.4×",
      kpiFpsSub: "2,469 vs. 558 FPS",
      kpiSize: "5.6×",
      kpiSizeSub: "36 vs. 203 MB",
      note: "Transfers the 7k N3DV allocator recipe unchanged to MeetRoom, reaching 2,469 FPS and 36 MB with sharper moving hands and shears."
    }
  };

  const splitStage = document.getElementById("splitStage");
  const splitBase = document.getElementById("splitBase");
  const splitOurs = document.getElementById("splitOurs");
  const splitPlayBtn = document.getElementById("splitPlayBtn");
  const splitPlayIcon = document.getElementById("splitPlayIcon");
  const splitScrub = document.getElementById("splitScrub");
  const splitFill = document.getElementById("splitFill");
  const splitTime = document.getElementById("splitTime");
  let splitRate = 1.0;

  function syncVideos() {
    if (!splitBase || !splitOurs) return;
    if (Math.abs(splitBase.currentTime - splitOurs.currentTime) > 0.06) {
      splitOurs.currentTime = splitBase.currentTime;
    }
    const dur = splitBase.duration || 0;
    const cur = splitBase.currentTime || 0;
    if (splitFill && dur > 0) splitFill.style.width = `${(cur / dur) * 100}%`;
    if (splitTime) splitTime.textContent = `${fmtTime(cur)} / ${fmtTime(dur)}`;
  }

  if (splitBase && splitOurs) {
    splitBase.addEventListener("timeupdate", syncVideos);
    splitBase.addEventListener("loadedmetadata", syncVideos);
    splitBase.addEventListener("play", () => {
      splitOurs.play().catch(() => {});
      if (splitPlayIcon) splitPlayIcon.innerHTML = PAUSE_SVG;
    });
    splitBase.addEventListener("pause", () => {
      splitOurs.pause();
      if (splitPlayIcon) splitPlayIcon.innerHTML = PLAY_SVG;
    });
  }

  if (splitPlayBtn && splitBase) {
    splitPlayBtn.addEventListener("click", () => {
      if (splitBase.paused) {
        splitBase.play().catch(() => {});
      } else {
        splitBase.pause();
      }
    });
  }

  if (splitScrub && splitBase && splitOurs) {
    splitScrub.addEventListener("click", (e) => {
      const rect = splitScrub.getBoundingClientRect();
      const frac = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
      if (splitBase.duration) {
        splitBase.currentTime = frac * splitBase.duration;
        splitOurs.currentTime = splitBase.currentTime;
        syncVideos();
      }
    });
  }

  document.querySelectorAll("[data-split-speed]").forEach((btn) => {
    btn.addEventListener("click", () => {
      splitRate = parseFloat(btn.dataset.splitSpeed) || 1.0;
      document.querySelectorAll("[data-split-speed]").forEach((b) =>
        b.setAttribute("aria-pressed", String(b === btn))
      );
      if (splitBase && splitOurs) {
        splitBase.playbackRate = splitRate;
        splitOurs.playbackRate = splitRate;
      }
    });
  });

  // View mode toggle: Split vs Lens
  let viewMode = "split";
  document.querySelectorAll("[data-view-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      viewMode = btn.dataset.viewMode;
      document.querySelectorAll("[data-view-mode]").forEach((b) =>
        b.setAttribute("aria-pressed", String(b === btn))
      );
      splitStage?.classList.toggle("mode-lens", viewMode === "lens");
    });
  });

  // Pointer drag / hover interaction on Split | Lens stage
  if (splitStage) {
    let dragging = false;
    const updatePointer = (e) => {
      const rect = splitStage.getBoundingClientRect();
      const x = Math.min(rect.width, Math.max(0, e.clientX - rect.left));
      const y = Math.min(rect.height, Math.max(0, e.clientY - rect.top));
      if (viewMode === "lens") {
        splitStage.style.setProperty("--lx", `${x}px`);
        splitStage.style.setProperty("--ly", `${y}px`);
      } else if (dragging) {
        splitStage.style.setProperty("--split", `${((x / rect.width) * 100).toFixed(2)}%`);
      }
    };
    splitStage.addEventListener("pointerdown", (e) => {
      dragging = true;
      splitStage.setPointerCapture(e.pointerId);
      updatePointer(e);
    });
    splitStage.addEventListener("pointermove", updatePointer);
    splitStage.addEventListener("pointerup", () => { dragging = false; });
    splitStage.addEventListener("pointercancel", () => { dragging = false; });
  }

  // Case thumbnail switcher
  document.querySelectorAll("[data-split-case]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.dataset.splitCase;
      const c = SPLIT_CASES[key];
      if (!c || !splitBase || !splitOurs || !splitStage) return;
      document.querySelectorAll("[data-split-case]").forEach((b) =>
        b.setAttribute("aria-pressed", String(b === btn))
      );
      splitStage.style.aspectRatio = c.aspect;
      document.getElementById("splitTitle").textContent = c.title;
      document.getElementById("splitSub").textContent = c.sub;
      document.getElementById("splitChipLeft").textContent = c.chipLeft;
      document.getElementById("splitChipRight").textContent = c.chipRight;
      document.getElementById("splitKpiFps").textContent = c.kpiFps;
      document.getElementById("splitKpiFpsSub").textContent = c.kpiFpsSub;
      document.getElementById("splitKpiSize").textContent = c.kpiSize;
      document.getElementById("splitKpiSizeSub").textContent = c.kpiSizeSub;
      document.getElementById("splitNote").textContent = c.note;

      splitBase.src = c.baseSrc;
      splitOurs.src = c.oursSrc;
      splitBase.playbackRate = splitRate;
      splitOurs.playbackRate = splitRate;
      Promise.all([splitBase.play(), splitOurs.play()]).catch(() => {});
    });
  });

  /* ==================== 3. MULTI-METHOD TRAJECTORY GALLERY ==================== */
  const CLIPS = {
    coffee_martini: {
      src: "assets/video/coffee_martini.mp4",
      poster: "assets/img/posters/coffee_martini.jpg",
      stats: "<strong>coffee_martini (7k, N3DV):</strong> Held-out cam00 reaches 28.84 dB PSNR at 1,671 FPS and 81 MB CPS with 7.0% active non-DC rows."
    },
    flame_salmon: {
      src: "assets/video/flame_salmon.mp4",
      poster: "assets/img/posters/flame_salmon.jpg",
      stats: "<strong>flame_salmon (7k, N3DV):</strong> Held-out cam00 reaches 29.14 dB PSNR at 1,692 FPS and 90 MB CPS with 7.3% active non-DC rows."
    },
    Theater: {
      src: "assets/video/Theater.mp4",
      poster: "assets/img/posters/Theater.jpg",
      stats: "<strong>Theater (20k, Technicolor):</strong> Held-out cam10 reaches 33.16 dB PSNR at 892 FPS, keeping the moving puppet's teeth distinct without motion smearing."
    },
    Fabien: {
      src: "assets/video/Fabien.mp4",
      poster: "assets/img/posters/Fabien.jpg",
      stats: "<strong>Fabien (20k, Technicolor):</strong> Held-out cam10 reaches 36.04 dB PSNR at 1,415 FPS and 94 MB CPS with fine facial and fabric detail."
    },
    Birthday: {
      src: "assets/video/Birthday.mp4",
      poster: "assets/img/posters/Birthday.jpg",
      stats: "<strong>Birthday (20k, Technicolor):</strong> Held-out cam10 reaches 30.25 dB PSNR (+4.56 dB over capped Uniform 4DSH) with crisp paper fans and printed dots."
    },
    Train: {
      src: "assets/video/Train.mp4",
      poster: "assets/img/posters/Train.jpg",
      stats: "<strong>Train (20k, Technicolor):</strong> Held-out cam10 reaches 32.57 dB PSNR at 1,107 FPS and 185 MB CPS across fast horizontal motion."
    },
    trimming: {
      src: "assets/video/trimming.mp4",
      poster: "assets/img/posters/trimming.jpg",
      stats: "<strong>trimming (7k, MeetRoom):</strong> Held-out cam00 reaches 32.76 dB PSNR at 2,469 FPS and 36 MB CPS (5.6× smaller than 7k Uniform 4DSH)."
    }
  };

  const compVideo = document.getElementById("compVideo");
  const compStats = document.getElementById("compStats");
  const compPlayBtn = document.getElementById("compPlayBtn");
  const compPlayIcon = document.getElementById("compPlayIcon");
  const compScrub = document.getElementById("compScrub");
  const compFill = document.getElementById("compFill");
  const compTime = document.getElementById("compTime");
  let compRate = 1.0;

  function updateCompProgress() {
    if (!compVideo) return;
    const dur = compVideo.duration || 0;
    const cur = compVideo.currentTime || 0;
    if (compFill && dur > 0) compFill.style.width = `${(cur / dur) * 100}%`;
    if (compTime) compTime.textContent = `${fmtTime(cur)} / ${fmtTime(dur)}`;
  }

  if (compVideo) {
    compVideo.addEventListener("timeupdate", updateCompProgress);
    compVideo.addEventListener("loadedmetadata", updateCompProgress);
    compVideo.addEventListener("play", () => { if (compPlayIcon) compPlayIcon.innerHTML = PAUSE_SVG; });
    compVideo.addEventListener("pause", () => { if (compPlayIcon) compPlayIcon.innerHTML = PLAY_SVG; });
  }

  if (compPlayBtn && compVideo) {
    compPlayBtn.addEventListener("click", () => {
      if (compVideo.paused) compVideo.play().catch(() => {});
      else compVideo.pause();
    });
  }

  if (compScrub && compVideo) {
    compScrub.addEventListener("click", (e) => {
      const rect = compScrub.getBoundingClientRect();
      const frac = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
      if (compVideo.duration) {
        compVideo.currentTime = frac * compVideo.duration;
        updateCompProgress();
      }
    });
  }

  document.querySelectorAll("[data-scene]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.dataset.scene;
      const item = CLIPS[key];
      if (!item || !compVideo) return;
      document.querySelectorAll("[data-scene]").forEach((b) =>
        b.setAttribute("aria-pressed", String(b === btn))
      );
      compVideo.poster = item.poster;
      compVideo.src = item.src;
      compVideo.playbackRate = compRate;
      if (compStats) compStats.innerHTML = item.stats;
      compVideo.play().catch(() => {});
    });
  });

  document.querySelectorAll("[data-comp-speed]").forEach((btn) => {
    btn.addEventListener("click", () => {
      compRate = parseFloat(btn.dataset.compSpeed) || 1.0;
      document.querySelectorAll("[data-comp-speed]").forEach((b) =>
        b.setAttribute("aria-pressed", String(b === btn))
      );
      if (compVideo) compVideo.playbackRate = compRate;
    });
  });

  /* ==================== 4. BENCHMARK TABLE TABS ==================== */
  const tabBtns = document.querySelectorAll("[data-bench-tab]");
  const tabPanels = document.querySelectorAll("[data-bench-panel]");
  tabBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.benchTab;
      tabBtns.forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
      tabPanels.forEach((p) => { p.hidden = p.dataset.benchPanel !== target; });
    });
  });

  /* ==================== 5. COPY BUTTONS ==================== */
  document.querySelectorAll("[data-copy-target]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const el = document.getElementById(btn.dataset.copyTarget);
      if (!el) return;
      try {
        await navigator.clipboard.writeText(el.textContent.trim());
        const prev = btn.textContent;
        btn.textContent = "Copied";
        setTimeout(() => { btn.textContent = prev; }, 1600);
      } catch (_) {}
    });
  });

  /* ==================== 6. DIALOG LIGHTBOX ==================== */
  const lb = document.getElementById("lightbox");
  const lbImg = document.getElementById("lightboxImg");
  if (lb && lbImg) {
    document.querySelectorAll(".fig-block img").forEach((img) => {
      img.addEventListener("click", () => {
        lbImg.src = img.src;
        lbImg.alt = img.alt;
        if (typeof lb.showModal === "function") lb.showModal();
      });
    });
    lb.addEventListener("click", () => lb.close());
  }

  /* ==================== 7. TOPBAR SCROLL SPY ==================== */
  const navLinks = Array.from(document.querySelectorAll(".nav a[href^='#']"));
  const sections = navLinks.map((a) => document.querySelector(a.getAttribute("href"))).filter(Boolean);
  if (sections.length) {
    const io = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            const id = "#" + entry.target.id;
            navLinks.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === id));
          }
        });
      },
      { rootMargin: "-22% 0px -66% 0px" }
    );
    sections.forEach((s) => io.observe(s));
  }

  /* ==================== 8. FLASHSPLAT 4D STUDIO EMBED & UPLOAD ==================== */
  const studioShell = document.getElementById("studioShell");
  const studioCover = document.getElementById("studioCover");
  const studioFileInput = document.getElementById("studioFileInput");
  const studioFolderInput = document.getElementById("studioFolderInput");
  const studioLiveUrl = document.getElementById("studioLiveUrl");
  const studioFullLink = document.getElementById("studioFullLink");
  const studioTrainPage = document.getElementById("studioTrainPage");
  let studioFrame = null;
  let studioReady = false;
  let pendingCall = null;

  function ensureStudio(query = "") {
    if (studioFullLink && query) studioFullLink.href = `viewer/${query}`;
    if (studioFrame) {
      if (query && !pendingCall) {
        studioReady = false;
        studioFrame.src = `viewer/index.html${query}`;
      }
      return studioFrame;
    }
    studioFrame = document.createElement("iframe");
    studioFrame.title = "FlashSplat Interactive 4D Studio";
    studioFrame.allow = "fullscreen";
    studioFrame.src = `viewer/index.html${query}`;
    studioFrame.addEventListener("load", () => {
      studioReady = true;
      if (pendingCall) {
        const fn = pendingCall;
        pendingCall = null;
        fn(studioFrame.contentWindow);
      }
    });
    if (studioCover) {
      studioCover.hidden = true;
      studioCover.remove();
    }
    studioShell?.appendChild(studioFrame);
    return studioFrame;
  }

  function forwardFilesToStudio(items) {
    if (!items.length) return;
    pendingCall = (win) => win.flashSplatOpenFiles?.(items);
    if (studioFrame && studioReady && studioFrame.contentWindow?.flashSplatOpenFiles) {
      const fn = pendingCall;
      pendingCall = null;
      fn(studioFrame.contentWindow);
    } else {
      ensureStudio("");
    }
  }

  async function readDroppedEntries(dataTransfer) {
    const walk = async (entry) => {
      if (entry.isFile) {
        const file = await new Promise((res, rej) => entry.file(res, rej));
        return [{ path: entry.fullPath.slice(1), file }];
      }
      const reader = entry.createReader();
      const children = [];
      for (;;) {
        const batch = await new Promise((res, rej) => reader.readEntries(res, rej));
        if (!batch.length) break;
        children.push(...batch);
      }
      return (await Promise.all(children.map(walk))).flat();
    };
    const entries = [...(dataTransfer.items || [])].map((i) => i.webkitGetAsEntry?.()).filter(Boolean);
    if (entries.length) return (await Promise.all(entries.map(walk))).flat();
    return [...(dataTransfer.files || [])].map((file) => ({ path: file.name, file }));
  }

  document.getElementById("studioLaunchBtn")?.addEventListener("click", () => ensureStudio(""));
  document.getElementById("studioUploadFiles")?.addEventListener("click", () => studioFileInput?.click());
  document.getElementById("studioCoverUploadBtn")?.addEventListener("click", () => studioFileInput?.click());
  document.getElementById("studioUploadFolder")?.addEventListener("click", () => studioFolderInput?.click());

  studioFileInput?.addEventListener("change", (e) => {
    const items = [...e.target.files].map((file) => ({ path: file.name, file }));
    e.target.value = "";
    forwardFilesToStudio(items);
  });

  studioFolderInput?.addEventListener("change", (e) => {
    const items = [...e.target.files].map((file) => ({ path: file.webkitRelativePath || file.name, file }));
    e.target.value = "";
    forwardFilesToStudio(items);
  });

  document.querySelectorAll("[data-studio-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const scene = btn.dataset.studioPreset;
      pendingCall = null;
      ensureStudio(`?scene=${encodeURIComponent(scene).replace(/%2F/g, "/")}`);
    });
  });

  function syncTrainLink() {
    const url = (studioLiveUrl?.value || "").trim();
    if (studioTrainPage) {
      studioTrainPage.href = url ? `viewer/train.html?live=${encodeURIComponent(url)}` : "viewer/train.html";
    }
  }
  studioLiveUrl?.addEventListener("input", syncTrainLink);
  syncTrainLink();

  document.getElementById("studioConnectLive")?.addEventListener("click", () => {
    const url = (studioLiveUrl?.value || "http://127.0.0.1:6010").trim();
    if (!url) return;
    if (studioFullLink) studioFullLink.href = `viewer/?live=${encodeURIComponent(url)}`;
    if (studioFrame && studioReady && studioFrame.contentWindow?.flashSplatConnectLive) {
      studioFrame.contentWindow.flashSplatConnectLive(url);
    } else {
      pendingCall = null;
      ensureStudio(`?live=${encodeURIComponent(url)}`);
    }
  });

  if (studioShell) {
    let dragDepth = 0;
    studioShell.addEventListener("dragenter", (e) => { e.preventDefault(); dragDepth++; studioShell.classList.add("is-dragover"); });
    studioShell.addEventListener("dragleave", (e) => { e.preventDefault(); dragDepth = Math.max(0, dragDepth - 1); if (!dragDepth) studioShell.classList.remove("is-dragover"); });
    studioShell.addEventListener("dragover", (e) => e.preventDefault());
    studioShell.addEventListener("drop", async (e) => {
      e.preventDefault();
      dragDepth = 0;
      studioShell.classList.remove("is-dragover");
      const items = await readDroppedEntries(e.dataTransfer);
      forwardFilesToStudio(items);
    });
  }
})();
