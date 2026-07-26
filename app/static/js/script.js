/**
 * RetinaScope — client-side UX enhancements.
 *
 * Progressive enhancement only: the form works as a plain POST + full-page
 * render without any of this JS (see app/routes.py predict_route). Nothing
 * here is required for correctness — it only makes the experience feel
 * more immediate: live preview, drag-and-drop, inline validation feedback,
 * a loading state on submit, and a reveal animation for the result.
 */

(function () {
  "use strict";

  const ALLOWED_EXTENSIONS = ["png", "jpg", "jpeg"];
  const MAX_BYTES = 10 * 1024 * 1024;

  document.addEventListener("DOMContentLoaded", () => {
    setupDropzone();
    setupFormSubmitState();
    animateResultReveal();
  });

  function setupDropzone() {
    const dropzone = document.getElementById("dropzone");
    const input = document.getElementById("image-input");
    const filenameEl = document.getElementById("dropzone-filename");
    const previewImg = document.getElementById("preview-image");
    const placeholder = document.getElementById("scope-placeholder");

    if (!dropzone || !input) return;

    input.addEventListener("change", () => {
      const file = input.files && input.files[0];
      if (!file) return;
      handleSelectedFile(file);
    });

    ["dragenter", "dragover"].forEach((eventName) => {
      dropzone.addEventListener(eventName, (event) => {
        event.preventDefault();
        dropzone.classList.add("rs-dropzone--drag");
      });
    });

    ["dragleave", "drop"].forEach((eventName) => {
      dropzone.addEventListener(eventName, (event) => {
        event.preventDefault();
        dropzone.classList.remove("rs-dropzone--drag");
      });
    });

    dropzone.addEventListener("drop", (event) => {
      const file = event.dataTransfer.files && event.dataTransfer.files[0];
      if (!file) return;

      // Assign the dropped file to the real input so the native form
      // submission (and server-side validation) sees it normally.
      const transfer = new DataTransfer();
      transfer.items.add(file);
      input.files = transfer.files;

      handleSelectedFile(file);
    });

    function handleSelectedFile(file) {
      const validationError = validateFileClientSide(file);
      if (validationError) {
        showInlineError(validationError);
        input.value = "";
        return;
      }

      if (filenameEl) {
        filenameEl.textContent = file.name;
      }

      if (previewImg) {
        const reader = new FileReader();
        reader.onload = (e) => {
          previewImg.src = e.target.result;
          previewImg.classList.remove("d-none");
          if (placeholder) placeholder.classList.add("d-none");
        };
        reader.readAsDataURL(file);
      }
    }
  }

  function validateFileClientSide(file) {
    const extension = (file.name.split(".").pop() || "").toLowerCase();
    if (!ALLOWED_EXTENSIONS.includes(extension)) {
      return `Unsupported file type. Allowed types: ${ALLOWED_EXTENSIONS.join(", ")}.`;
    }
    if (file.size > MAX_BYTES) {
      return "File is too large. Maximum size is 10 MB.";
    }
    return null;
  }

  function showInlineError(message) {
    let container = document.querySelector(".rs-alerts");
    if (!container) {
      container = document.createElement("div");
      container.className = "rs-alerts";
      const form = document.getElementById("upload-form");
      form.parentNode.insertBefore(container, form);
    }

    const alert = document.createElement("div");
    alert.className = "alert alert-danger rs-alert";
    alert.setAttribute("role", "alert");
    alert.textContent = message;

    container.innerHTML = "";
    container.appendChild(alert);
  }

  function setupFormSubmitState() {
    const form = document.getElementById("upload-form");
    const submitBtn = document.getElementById("submit-btn");
    if (!form || !submitBtn) return;

    form.addEventListener("submit", (event) => {
      const input = document.getElementById("image-input");
      const file = input.files && input.files[0];

      if (!file) return; // let native "required" validation handle it

      const validationError = validateFileClientSide(file);
      if (validationError) {
        event.preventDefault();
        showInlineError(validationError);
        return;
      }

      submitBtn.classList.add("rs-btn-primary--loading");
      submitBtn.setAttribute("disabled", "true");
      submitBtn.querySelector(".rs-btn-label").textContent = "Analyzing…";
    });
  }

  function animateResultReveal() {
    const pointer = document.querySelector(".rs-spectrum__pointer");
    const bars = document.querySelectorAll(".rs-breakdown__bar");

    if (!pointer && bars.length === 0) return;

    // Capture server-rendered target positions, collapse to zero, then
    // restore on the next frame so the CSS transition actually animates
    // in (a value that's correct from first paint never transitions).
    const targetLeft = pointer ? pointer.style.left : null;
    const targetWidths = Array.from(bars).map((bar) => bar.style.width);

    if (pointer) pointer.style.left = "0%";
    bars.forEach((bar) => { bar.style.width = "0%"; });

    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        if (pointer && targetLeft !== null) pointer.style.left = targetLeft;
        bars.forEach((bar, i) => { bar.style.width = targetWidths[i]; });
      });
    });
  }
})();
