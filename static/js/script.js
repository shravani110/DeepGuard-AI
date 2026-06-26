/* ═══════════════════════════════════════════════════════════════════
   DeepGuard AI — Enhanced UI Script
   ═══════════════════════════════════════════════════════════════════ */

document.addEventListener("DOMContentLoaded", () => {

  /* ──────────────────────────────────────────────────────────────────
     1. ANIMATED CANVAS BACKGROUND (Mesh Grid + Particles)
  ────────────────────────────────────────────────────────────────── */
  const canvas = document.getElementById("bg-canvas");
  if (canvas) {
    const ctx = canvas.getContext("2d");
    let W, H, particles = [], animId;

    const PARTICLE_COUNT = 55;
    const GRID_SPACING   = 60;
    const PARTICLE_COLOR = "rgba(0, 245, 255, ";
    const LINE_COLOR     = "rgba(0, 245, 255, 0.04)";

    function resize() {
      W = canvas.width  = window.innerWidth;
      H = canvas.height = window.innerHeight;
    }
    resize();
    window.addEventListener("resize", resize);

    function createParticles() {
      particles = [];
      for (let i = 0; i < PARTICLE_COUNT; i++) {
        particles.push({
          x:  Math.random() * W,
          y:  Math.random() * H,
          vx: (Math.random() - 0.5) * 0.35,
          vy: (Math.random() - 0.5) * 0.35,
          r:  Math.random() * 1.5 + 0.5,
          a:  Math.random() * 0.6 + 0.2,
        });
      }
    }
    createParticles();

    function drawGrid() {
      ctx.strokeStyle = LINE_COLOR;
      ctx.lineWidth = 0.5;
      for (let x = 0; x < W; x += GRID_SPACING) {
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, H);
        ctx.stroke();
      }
      for (let y = 0; y < H; y += GRID_SPACING) {
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(W, y);
        ctx.stroke();
      }
    }

    function drawParticles() {
      particles.forEach(p => {
        p.x += p.vx;
        p.y += p.vy;
        if (p.x < 0) p.x = W;
        if (p.x > W) p.x = 0;
        if (p.y < 0) p.y = H;
        if (p.y > H) p.y = 0;

        ctx.beginPath();
        ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
        ctx.fillStyle = PARTICLE_COLOR + p.a + ")";
        ctx.fill();
      });
    }

    function drawConnections() {
      const maxDist = 140;
      for (let i = 0; i < particles.length; i++) {
        for (let j = i + 1; j < particles.length; j++) {
          const dx = particles[i].x - particles[j].x;
          const dy = particles[i].y - particles[j].y;
          const d  = Math.sqrt(dx * dx + dy * dy);
          if (d < maxDist) {
            const alpha = (1 - d / maxDist) * 0.12;
            ctx.beginPath();
            ctx.moveTo(particles[i].x, particles[i].y);
            ctx.lineTo(particles[j].x, particles[j].y);
            ctx.strokeStyle = PARTICLE_COLOR + alpha + ")";
            ctx.lineWidth = 0.7;
            ctx.stroke();
          }
        }
      }
    }

    function animate() {
      ctx.clearRect(0, 0, W, H);
      drawGrid();
      drawConnections();
      drawParticles();
      animId = requestAnimationFrame(animate);
    }
    animate();
  }

  /* ──────────────────────────────────────────────────────────────────
     2. NAVBAR — scroll behaviour + hamburger
  ────────────────────────────────────────────────────────────────── */
  const navbar    = document.getElementById("navbar");
  const hamburger = document.getElementById("nav-hamburger");
  const navLinks  = document.getElementById("nav-links");

  if (navbar) {
    const onScroll = () => {
      navbar.classList.toggle("scrolled", window.scrollY > 40);
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
  }

  if (hamburger && navLinks) {
    hamburger.addEventListener("click", () => {
      const open = navLinks.classList.toggle("open");
      hamburger.classList.toggle("open", open);
      hamburger.setAttribute("aria-expanded", String(open));
    });
    // Close on nav link click
    navLinks.querySelectorAll(".nav-link").forEach(a => {
      a.addEventListener("click", () => {
        navLinks.classList.remove("open");
        hamburger.classList.remove("open");
        hamburger.setAttribute("aria-expanded", "false");
      });
    });
  }

  /* ──────────────────────────────────────────────────────────────────
     3. SCROLL REVEAL animations
  ────────────────────────────────────────────────────────────────── */
  const revealEls = document.querySelectorAll(".feature-card, .studio-panel, .about-text, .hero-stats");
  revealEls.forEach(el => el.classList.add("reveal"));

  const revealObserver = new IntersectionObserver((entries) => {
    entries.forEach((entry, i) => {
      if (entry.isIntersecting) {
        setTimeout(() => {
          entry.target.classList.add("visible");
        }, 80 * i);
        revealObserver.unobserve(entry.target);
      }
    });
  }, { threshold: 0.1 });

  revealEls.forEach(el => revealObserver.observe(el));

  /* ──────────────────────────────────────────────────────────────────
     4. HERO STAT COUNTER animation
  ────────────────────────────────────────────────────────────────── */
  function animateCounter(el, target, decimals, duration) {
    const start    = performance.now();
    const startVal = 0;

    function step(now) {
      const elapsed  = now - start;
      const progress = Math.min(elapsed / duration, 1);
      const eased    = 1 - Math.pow(1 - progress, 4); // ease-out-quart
      const value    = startVal + (target - startVal) * eased;
      el.textContent = value.toFixed(decimals);
      if (progress < 1) requestAnimationFrame(step);
    }
    requestAnimationFrame(step);
  }

  const statObserver = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
      if (entry.isIntersecting) {
        const nums = entry.target.querySelectorAll(".stat-num");
        nums.forEach(num => {
          const target   = parseFloat(num.dataset.target);
          const decimals = (num.dataset.target.includes(".")) ? 1 : 0;
          animateCounter(num, target, decimals, 2000);
        });
        statObserver.unobserve(entry.target);
      }
    });
  }, { threshold: 0.5 });

  const statsEl = document.querySelector(".hero-stats");
  if (statsEl) statObserver.observe(statsEl);

  /* ──────────────────────────────────────────────────────────────────
     5. SMOOTH SCROLL for hero CTA link
  ────────────────────────────────────────────────────────────────── */
  document.querySelectorAll('a[href^="#"]').forEach(anchor => {
    anchor.addEventListener("click", (e) => {
      const target = document.querySelector(anchor.getAttribute("href"));
      if (target) {
        e.preventDefault();
        target.scrollIntoView({ behavior: "smooth", block: "start" });
      }
    });
  });

  /* ──────────────────────────────────────────────────────────────────
     6. TAB SWITCHING
  ────────────────────────────────────────────────────────────────── */
  const panelTabs    = document.querySelectorAll(".panel-tab");
  const tabContents  = document.querySelectorAll(".tab-content");

  panelTabs.forEach(btn => {
    btn.addEventListener("click", () => {
      panelTabs.forEach(b => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      tabContents.forEach(c => c.classList.remove("active"));

      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      const targetTab = document.getElementById(`${btn.dataset.tab}-tab`);
      if (targetTab) targetTab.classList.add("active");

      resetReport();
      hideError();
    });
  });

  /* ──────────────────────────────────────────────────────────────────
     7. DROPZONE SETUP (shared logic)
  ────────────────────────────────────────────────────────────────── */
  setupDropzone("audio-dropzone", "audio-input", "audio-filename");
  setupDropzone("image-dropzone", "image-input", "image-filename");

  function setupDropzone(zoneId, inputId, filenameId) {
    const zone    = document.getElementById(zoneId);
    const input   = document.getElementById(inputId);
    const display = document.getElementById(filenameId);
    if (!zone || !input || !display) return;

    // Click to browse
    zone.addEventListener("click", () => input.click());
    zone.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") input.click(); });

    // File selected via input
    input.addEventListener("change", () => {
      if (input.files.length > 0) {
        display.textContent = "📎 " + input.files[0].name;
      }
    });

    // Drag events
    ["dragenter", "dragover"].forEach(evt => {
      zone.addEventListener(evt, e => {
        e.preventDefault();
        zone.classList.add("dragover");
      });
    });

    ["dragleave", "drop"].forEach(evt => {
      zone.addEventListener(evt, e => {
        e.preventDefault();
        zone.classList.remove("dragover");
      });
    });

    zone.addEventListener("drop", e => {
      const files = e.dataTransfer.files;
      if (files.length > 0) {
        // Attempt to assign files to input
        try { input.files = files; } catch (err) { /* ignore */ }
        display.textContent = "📎 " + files[0].name;
      }
    });
  }

  /* ──────────────────────────────────────────────────────────────────
     8. FORM SUBMISSIONS
  ────────────────────────────────────────────────────────────────── */
  document.getElementById("audio-form").addEventListener("submit", e => handleSubmit(e, "audio-input"));
  document.getElementById("image-form").addEventListener("submit", e => handleSubmit(e, "image-input"));

  async function handleSubmit(event, inputId) {
    event.preventDefault();
    const form      = event.target;
    const mediaType = form.dataset.mediaType;
    const input     = document.getElementById(inputId);

    if (!input.files || input.files.length === 0) {
      showError("Please select a file before analyzing.");
      return;
    }

    const file = input.files[0];
    if (file.size > 100 * 1024 * 1024) {
      showError("File exceeds the 100MB upload limit.");
      return;
    }

    resetReport();
    hideError();
    setLoading(true);
    toggleSubmitButtons(true);

    const formData = new FormData();
    formData.append("file", file);
    formData.append("media_type", mediaType);

    // Cycle through loading messages
    const steps = [
      "Initializing forensic pipeline...",
      "Extracting neural features...",
      "Running anomaly detection...",
      "Generating threat assessment...",
      "Compiling forensic report...",
    ];
    let stepIdx = 0;
    const loadingStep = document.getElementById("loading-step");
    const stepInterval = setInterval(() => {
      stepIdx = (stepIdx + 1) % steps.length;
      if (loadingStep) {
        loadingStep.style.animation = "none";
        void loadingStep.offsetWidth; // force reflow
        loadingStep.style.animation = "";
        loadingStep.textContent = steps[stepIdx];
      }
    }, 900);

    try {
      const response = await fetch("/api/analyze", {
        method: "POST",
        body: formData,
      });
      const data = await response.json();

      if (!response.ok) {
        showError(data.error || "Analysis failed. Please try again.");
        return;
      }
      renderReport(data, mediaType, file);
    } catch (err) {
      showError("Network error: could not reach the DeepGuard AI server.");
    } finally {
      clearInterval(stepInterval);
      setLoading(false);
      toggleSubmitButtons(false);
    }
  }

  function toggleSubmitButtons(disabled) {
    document.querySelectorAll(".analyze-btn").forEach(btn => btn.disabled = disabled);
  }

  function setLoading(isLoading) {
    const overlay = document.getElementById("loading-overlay");
    if (overlay) overlay.classList.toggle("active", isLoading);
  }

  function showError(message) {
    const banner = document.getElementById("error-banner");
    if (banner) {
      banner.textContent = message;
      banner.hidden = false;
    }
  }

  function hideError() {
    const banner = document.getElementById("error-banner");
    if (banner) {
      banner.hidden = true;
      banner.textContent = "";
    }
  }

  /* ──────────────────────────────────────────────────────────────────
     9. REPORT RENDERING
  ────────────────────────────────────────────────────────────────── */
  const reportCard       = document.getElementById("report-card");
  const reportImgPreview = document.getElementById("report-image-preview");
  const reportHeatmap    = document.getElementById("report-heatmap");
  const reportAudioIcon  = document.getElementById("report-audio-icon");
  const heatmapLegend    = document.getElementById("heatmap-legend");
  const verdictBanner    = document.getElementById("verdict-banner");
  const verdictText      = document.getElementById("verdict-text");
  const verdictIconSafe  = document.getElementById("verdict-icon-safe");
  const verdictIconDanger= document.getElementById("verdict-icon-danger");
  const confidenceFill   = document.getElementById("confidence-bar-fill");
  const confidenceValue  = document.getElementById("confidence-value");
  const riskValue        = document.getElementById("risk-value");
  const anomalyList      = document.getElementById("anomaly-list");

  function resetReport() {
    if (!reportCard) return;
    reportCard.classList.remove("active");
    if (reportImgPreview) {
      if (reportImgPreview.src && reportImgPreview.src.startsWith("blob:")) {
        URL.revokeObjectURL(reportImgPreview.src);
      }
      reportImgPreview.src = "";
      reportImgPreview.hidden = true;
    }
    if (reportHeatmap)   { reportHeatmap.src = ""; reportHeatmap.hidden = true; }
    if (reportAudioIcon) reportAudioIcon.hidden = true;
    if (heatmapLegend)   heatmapLegend.hidden = true;
    if (confidenceFill)  { confidenceFill.style.width = "0%"; confidenceFill.className = "confidence-fill"; }
  }

  function renderReport(data, mediaType, file) {
    if (!reportCard) return;
    const isFraud = data.is_fraud;

    // Verdict
    if (verdictText) verdictText.textContent = data.prediction;
    if (verdictBanner) {
      verdictBanner.classList.remove("safe", "danger");
      verdictBanner.classList.add(isFraud ? "danger" : "safe");
    }
    // Icons
    if (verdictIconSafe)   verdictIconSafe.hidden   = isFraud;
    if (verdictIconDanger) verdictIconDanger.hidden = !isFraud;

    // Confidence bar — animate after a small delay
    if (confidenceFill) {
      confidenceFill.classList.remove("safe", "danger");
      setTimeout(() => {
        confidenceFill.style.width = `${data.confidence}%`;
        confidenceFill.classList.add(isFraud ? "danger" : "safe");
      }, 150);
    }
    if (confidenceValue) confidenceValue.textContent = `${data.confidence}%`;

    // Risk badge
    if (riskValue) {
      riskValue.textContent = data.risk_level;
      riskValue.style.background = isFraud
        ? "rgba(255,45,85,0.12)"
        : "rgba(0,230,118,0.12)";
      riskValue.style.color  = isFraud ? "var(--danger)" : "var(--safe)";
      riskValue.style.border = `1px solid ${isFraud ? "rgba(255,45,85,0.3)" : "rgba(0,230,118,0.3)"}`;
      riskValue.style.padding = "4px 12px";
      riskValue.style.borderRadius = "100px";
    }

    // Anomaly notes with staggered animation
    if (anomalyList) {
      anomalyList.innerHTML = "";
      (data.anomaly_notes || []).forEach((note, idx) => {
        const li = document.createElement("li");
        li.textContent = note;
        if (isFraud) li.classList.add("danger-note");
        li.style.animationDelay = `${idx * 100}ms`;
        anomalyList.appendChild(li);
      });
    }

    // Media preview
    if (mediaType === "image") {
      if (reportImgPreview) {
        const objectUrl = URL.createObjectURL(file);
        reportImgPreview.src    = objectUrl;
        reportImgPreview.hidden = false;
      }
      if (data.heatmap_url && reportHeatmap) {
        reportHeatmap.src    = data.heatmap_url;
        reportHeatmap.hidden = false;
        if (heatmapLegend) heatmapLegend.hidden = false;
      }
    } else {
      if (reportAudioIcon) reportAudioIcon.hidden = false;
    }

    // Show card
    reportCard.classList.add("active");
    setTimeout(() => {
      reportCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }, 100);
  }

}); // end DOMContentLoaded
