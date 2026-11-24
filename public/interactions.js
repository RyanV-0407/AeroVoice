/**
 * AeroVoice KWS • Global Cursor & Interactions Engine
 * 1. Precision Custom Dual Cursor: Inner dot + Outer smooth trailing fluid ring
 * 2. Velocity-responsive scaling & particle comet trail on cursor movement
 * 3. Magnetic snap on buttons, chips, and links
 * 4. 3D Card Parallax Tilt on Hover
 * 5. Persistent Dark / Light Mode
 */

(function () {
  // --- 1. Theme Management ---
  const THEME_KEY = "aerovoice-theme";
  const root = document.documentElement;

  function getPreferredTheme() {
    const saved = localStorage.getItem(THEME_KEY);
    if (saved) return saved;
    return window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
  }

  function applyTheme(theme) {
    if (theme === "light") {
      root.classList.add("light-mode");
      root.classList.remove("dark-mode");
    } else {
      root.classList.add("dark-mode");
      root.classList.remove("light-mode");
    }
    localStorage.setItem(THEME_KEY, theme);
    updateThemeToggleIcons(theme);
  }

  function updateThemeToggleIcons(theme) {
    const toggleBtns = document.querySelectorAll(".theme-toggle-btn");
    toggleBtns.forEach((btn) => {
      const sunIcon = btn.querySelector(".icon-sun");
      const moonIcon = btn.querySelector(".icon-moon");
      if (sunIcon && moonIcon) {
        if (theme === "light") {
          sunIcon.style.display = "none";
          moonIcon.style.display = "block";
        } else {
          sunIcon.style.display = "block";
          moonIcon.style.display = "none";
        }
      }
    });
  }

  const initialTheme = getPreferredTheme();
  applyTheme(initialTheme);

  // --- 2. Custom Magnetic Dual-Ring Cursor with Particle Trail ---
  // Create cursor DOM elements
  const cursorDot = document.createElement("div");
  cursorDot.className = "custom-cursor-dot";
  
  const cursorRing = document.createElement("div");
  cursorRing.className = "custom-cursor-ring";

  document.body.appendChild(cursorDot);
  document.body.appendChild(cursorRing);

  let mouseX = -100;
  let mouseY = -100;
  let ringX = -100;
  let ringY = -100;
  let lastX = -100;
  let lastY = -100;
  let ringScale = 1;
  let isHoveringInteractive = false;
  let isMouseDown = false;

  window.addEventListener("mousemove", (e) => {
    mouseX = e.clientX;
    mouseY = e.clientY;

    cursorDot.style.opacity = "1";
    cursorRing.style.opacity = "1";

    // Immediate positioning for sharp center dot
    cursorDot.style.transform = `translate3d(${mouseX}px, ${mouseY}px, 0)`;

    // Spawn subtle particle sparkle when mouse moves briskly
    const dist = Math.hypot(mouseX - lastX, mouseY - lastY);
    if (dist > 8 && Math.random() < 0.35) {
      spawnCursorParticle(mouseX, mouseY);
      lastX = mouseX;
      lastY = mouseY;
    }

    // Set CSS mouse coordinates for card radial spotlights
    root.style.setProperty("--mouse-x", `${mouseX}px`);
    root.style.setProperty("--mouse-y", `${mouseY}px`);
  });

  window.addEventListener("mousedown", () => {
    isMouseDown = true;
    cursorRing.classList.add("cursor-click");
  });

  window.addEventListener("mouseup", () => {
    isMouseDown = false;
    cursorRing.classList.remove("cursor-click");
  });

  window.addEventListener("mouseleave", () => {
    cursorDot.style.opacity = "0";
    cursorRing.style.opacity = "0";
  });

  // Particle sparkle element creation
  function spawnCursorParticle(x, y) {
    const particle = document.createElement("div");
    particle.className = "cursor-particle";
    const size = Math.random() * 4 + 2;
    const offsetX = (Math.random() - 0.5) * 14;
    const offsetY = (Math.random() - 0.5) * 14;

    particle.style.width = `${size}px`;
    particle.style.height = `${size}px`;
    particle.style.left = `${x + offsetX}px`;
    particle.style.top = `${y + offsetY}px`;

    document.body.appendChild(particle);
    setTimeout(() => {
      particle.remove();
    }, 450);
  }

  // Smooth lerp 60fps loop for outer ring
  function animateCursor() {
    // Smooth trailing physics
    ringX += (mouseX - ringX) * 0.18;
    ringY += (mouseY - ringY) * 0.18;

    // Calculate speed for dynamic velocity-based stretching
    const vx = mouseX - ringX;
    const vy = mouseY - ringY;
    const velocity = Math.hypot(vx, vy);
    const stretch = Math.min(0.25, velocity * 0.003);

    const scale = isMouseDown ? 0.75 : isHoveringInteractive ? 1.6 : 1;
    const angle = Math.atan2(vy, vx) * (180 / Math.PI);

    cursorRing.style.transform = `translate3d(${ringX}px, ${ringY}px, 0) rotate(${angle}deg) scale(${scale + stretch}, ${scale - stretch})`;

    requestAnimationFrame(animateCursor);
  }
  requestAnimationFrame(animateCursor);

  // --- 3. Magnetic Hover Snap on Interactive Elements ---
  function initMagneticElements() {
    const interactives = document.querySelectorAll(
      "a, button, .btn, .sample-chip, .nav-item, .theme-toggle-btn, .svg-node, .stat-card"
    );

    interactives.forEach((el) => {
      el.addEventListener("mouseenter", () => {
        isHoveringInteractive = true;
        cursorRing.classList.add("cursor-hover");
      });

      el.addEventListener("mousemove", (e) => {
        if (!el.classList.contains("stat-card")) {
          // Subtle magnetic pull towards element center
          const rect = el.getBoundingClientRect();
          const centerX = rect.left + rect.width / 2;
          const centerY = rect.top + rect.height / 2;
          const pullX = (e.clientX - centerX) * 0.2;
          const pullY = (e.clientY - centerY) * 0.2;
          el.style.transform = `translate3d(${pullX}px, ${pullY}px, 0)`;
        }
      });

      el.addEventListener("mouseleave", () => {
        isHoveringInteractive = false;
        cursorRing.classList.remove("cursor-hover");
        el.style.transform = "";
      });
    });
  }

  // --- 4. 3D Card Parallax Tilt on Hover ---
  function init3DCardTilt() {
    const tiltCards = document.querySelectorAll(
      ".panel, .stat-card, .chart-panel, .pipeline-card, .drawio-container, .spotlight-box"
    );

    tiltCards.forEach((card) => {
      card.addEventListener("mousemove", (e) => {
        const rect = card.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const y = e.clientY - rect.top;

        card.style.setProperty("--card-mouse-x", `${x}px`);
        card.style.setProperty("--card-mouse-y", `${y}px`);

        const centerX = rect.width / 2;
        const centerY = rect.height / 2;
        const rotateX = ((y - centerY) / centerY) * -4.0;
        const rotateY = ((x - centerX) / centerX) * 4.0;

        card.style.transform = `perspective(1000px) rotateX(${rotateX}deg) rotateY(${rotateY}deg) translateY(-4px)`;
      });

      card.addEventListener("mouseleave", () => {
        card.style.transform = "perspective(1000px) rotateX(0deg) rotateY(0deg) translateY(0px)";
      });
    });
  }

  // --- Initialization ---
  window.addEventListener("DOMContentLoaded", () => {
    // Theme toggle
    const toggleBtns = document.querySelectorAll(".theme-toggle-btn");
    toggleBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const current = root.classList.contains("light-mode") ? "light" : "dark";
        const nextTheme = current === "light" ? "dark" : "light";
        applyTheme(nextTheme);
      });
    });
    updateThemeToggleIcons(initialTheme);

    // Interactive systems
    initMagneticElements();
    init3DCardTilt();
  });
})();
