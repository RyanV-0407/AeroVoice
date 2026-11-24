/**
 * AeroVoice KWS • Global Interactions Engine
 * Features:
 * 1. Fluid Mouse Spotlight Glow (follows cursor across background & interactive cards)
 * 2. 3D Card Parallax Tilt on Hover
 * 3. Persistent Dark / Light Mode with smooth transition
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

  // Initial Theme Application
  const initialTheme = getPreferredTheme();
  applyTheme(initialTheme);

  // --- 2. Dynamic Mouse Movement Glow Tracker ---
  const cursorGlow = document.createElement("div");
  cursorGlow.className = "cursor-follower-glow";
  document.body.appendChild(cursorGlow);

  let mouseX = window.innerWidth / 2;
  let mouseY = window.innerHeight / 2;
  let currentX = mouseX;
  let currentY = mouseY;

  window.addEventListener("mousemove", (e) => {
    mouseX = e.clientX;
    mouseY = e.clientY;

    // Update CSS custom properties for radial card spotlights
    root.style.setProperty("--mouse-x", `${e.clientX}px`);
    root.style.setProperty("--mouse-y", `${e.clientY}px`);
  });

  // Smooth lerp animation for cursor ambient orb
  function animateFollower() {
    currentX += (mouseX - currentX) * 0.12;
    currentY += (mouseY - currentY) * 0.12;
    cursorGlow.style.transform = `translate3d(${currentX}px, ${currentY}px, 0)`;
    requestAnimationFrame(animateFollower);
  }
  requestAnimationFrame(animateFollower);

  // --- 3. 3D Card Tilt & Micro-Parallax Effect on Mouse Move ---
  function init3DCardTilt() {
    const tiltCards = document.querySelectorAll(
      ".panel, .stat-card, .chart-panel, .pipeline-card, .drawio-container, .spotlight-box"
    );

    tiltCards.forEach((card) => {
      card.addEventListener("mousemove", (e) => {
        const rect = card.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const y = e.clientY - rect.top;

        // Card relative mouse position for inner spotlight
        card.style.setProperty("--card-mouse-x", `${x}px`);
        card.style.setProperty("--card-mouse-y", `${y}px`);

        // Subtle 3D rotation (max ~4.5 degrees)
        const centerX = rect.width / 2;
        const centerY = rect.height / 2;
        const rotateX = ((y - centerY) / centerY) * -3.5;
        const rotateY = ((x - centerX) / centerX) * 3.5;

        card.style.transform = `perspective(1000px) rotateX(${rotateX}deg) rotateY(${rotateY}deg) translateY(-3px)`;
      });

      card.addEventListener("mouseleave", () => {
        card.style.transform = "perspective(1000px) rotateX(0deg) rotateY(0deg) translateY(0px)";
      });
    });
  }

  // --- DOM Ready ---
  window.addEventListener("DOMContentLoaded", () => {
    // Setup Theme Buttons
    const toggleBtns = document.querySelectorAll(".theme-toggle-btn");
    toggleBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const current = root.classList.contains("light-mode") ? "light" : "dark";
        const nextTheme = current === "light" ? "dark" : "light";
        applyTheme(nextTheme);
      });
    });
    updateThemeToggleIcons(initialTheme);

    // Init 3D card tilt
    init3DCardTilt();
  });
})();
