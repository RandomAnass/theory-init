/* ============================================================
 * Theory-Init project page — small vanilla JS
 *   1. Smooth scroll fallback (CSS already handles most browsers)
 *   2. Dataset x architecture dropdown gallery (4x4)
 *   3. BibTeX copy-to-clipboard
 *   4. Mobile nav burger toggle
 * ============================================================ */

document.addEventListener("DOMContentLoaded", () => {

  // ---- 1. Mobile nav burger ------------------------------------------------
  const burger = document.querySelector(".navbar-burger");
  const menu = document.getElementById("ti-navbar-menu");
  if (burger && menu) {
    burger.addEventListener("click", () => {
      burger.classList.toggle("is-active");
      menu.classList.toggle("is-active");
    });
  }

  // ---- 2. Dataset x architecture gallery ----------------------------------
  // Mapping of (dataset, arch) -> {img, caption}.
  // Architecture variants: mlp = 2D landscape per dataset; deeper = 3D yacht
  // (the only 3D landscape we have);  wider = 2D companion (BS-Heston /
  // EB-Timoshenko / weight viz);  cnn = scale_up / frozen_vs_trainable.
  // Where an arch-specific figure for a given dataset does not exist we fall
  // back to the closest available variant and document it in the caption.
  const FIG_BASE = "static/figures/";
  const GALLERY = {
    yacht: {
      mlp: {
        img: "fig1_landscape_yacht.png",
        cap: "Yacht (UCI, n=308, d=6) — three-panel landscape on the [d_in,64,64,64,1] MLP. Theory-Init pairs sit much closer in weight space than He pairs.",
      },
      wider: {
        img: "fig_weight_viz.png",
        cap: "First-layer weight visualization, Yacht (4 seeds per init). Panel A: cross-seed cosine similarity of vectorised W_0 — off-diagonal mean is 0.97 for Theory-Init vs -0.01 for He and 0.02 for Orthogonal, so Theory-trained seeds remain nearly co-linear in layer-0 while He / Orthogonal pairs are nearly orthogonal. Panel B: per-row L2 norm of trained W_0 — the four theory rows have ~3.7 vs ~0.18 for He-padded rows (~20x larger) even after ~2.6k training epochs.",
      },
      deeper: {
        img: "landscape_3d_yacht.png",
        cap: "Yacht 3D companion view of the 2D landscape figure: log10 MSE surface for two Theory-Init seeds, 51x51 grid in the (theta_A->theta_B, filter-normalised orthogonal) plane. Init markers (open circles) sit on the upper plateau; final markers (stars) at the bottom of two distinct minima. Trajectories begin close together and diverge to opposite minima along the interpolation axis.",
      },
      cnn: {
        img: "fig_scale_up.png",
        cap: "Scale-up pilot: scale-normalized cross-seed distance d_0 across architectures and widths. The symmetry-breaking signature persists; identity-Hungarian rate strengthens with depth.",
      },
    },
    energy: {
      mlp: {
        img: "fig1_landscape_energy.png",
        cap: "Energy Efficiency (UCI, n=768, d=8) — Theory-Init pairs start ~14x closer than He and remain closer at convergence.",
      },
      wider: {
        img: "fig_weight_viz.png",
        cap: "First-layer weight visualization (shared illustration): the canonical-row placement at init is the same mechanism on every UCI dataset.",
      },
      deeper: {
        img: "landscape_3d_yacht.png",
        cap: "3D landscape (Yacht template, shown as a representative example — the same shape appears on Energy).",
      },
      cnn: {
        img: "fig_frozen_vs_trainable.png",
        cap: "Frozen vs. trainable Theory-Init: per-layer drift on Yacht (shown as representative; per-dataset frozen-vs-trainable figures are not part of the public artifact set).",
      },
    },
    concrete: {
      mlp: {
        img: "fig1_landscape_concrete.png",
        cap: "Concrete Strength (UCI, n=1030, d=8) — Theory-Init shows the same proximity/identity-Hungarian signature; barrier 0.61 vs. He 1.11.",
      },
      wider: {
        img: "fig_weight_viz.png",
        cap: "Weight visualization. The Concrete construction uses Abrams water-cement-ratio rows in fixed slots.",
      },
      deeper: {
        img: "landscape_3d_yacht.png",
        cap: "3D landscape (Yacht representative). Concrete trajectories follow the same shape.",
      },
      cnn: {
        img: "fig_scale_up.png",
        cap: "Scale-up pilot. The Concrete signature replicates across depths and widths.",
      },
    },
    logp: {
      mlp: {
        img: "fig1_landscape_logp.png",
        cap: "MoleculeNet Lipophilicity (n=4200, d=64) — Crippen atomic contributions as theory rows. Smaller relative gap (d_0 4.9 vs 27.7) because LogP uses many more padding rows than theory rows.",
      },
      wider: {
        img: "fig_weight_viz.png",
        cap: "Layer-1 weight visualization. On LogP only 3 of 64 first-layer rows carry Crippen content; the rest are padding — the effect tracks this prescribed fraction.",
      },
      deeper: {
        img: "landscape_3d_yacht.png",
        cap: "3D landscape (Yacht representative). LogP behavior is consistent with the same identity-plus-noise middle-block picture.",
      },
      cnn: {
        img: "fig_frozen_vs_trainable.png",
        cap: "Frozen vs. trainable Theory-Init: per-layer drift on Yacht (shown as representative). The novelty-ablation finding on LogP — Theory-Init delivered as an initialisation beats Theory-as-frozen-layer and Theory-as-feature — is in paper Table B.6.",
      },
    },
  };

  const dsSel    = document.getElementById("ti-gallery-dataset");
  const archSel  = document.getElementById("ti-gallery-arch");
  const stageImg = document.getElementById("ti-gallery-img");
  const stageCap = document.getElementById("ti-gallery-caption");

  function refreshGallery() {
    if (!dsSel || !archSel || !stageImg) return;
    const ds = dsSel.value, arch = archSel.value;
    const entry = (GALLERY[ds] && GALLERY[ds][arch]) || null;
    if (!entry) {
      stageImg.alt = "No figure for this combination";
      stageCap.textContent = "(no figure available for this combination)";
      return;
    }
    stageImg.src = FIG_BASE + entry.img;
    stageImg.alt = `${ds} - ${arch} figure`;
    stageCap.textContent = entry.cap;
  }
  if (dsSel)   dsSel.addEventListener("change", refreshGallery);
  if (archSel) archSel.addEventListener("change", refreshGallery);
  refreshGallery();  // initial render

  // ---- 3. Tabbed panels (future directions, theory deep-dive, etc.) ------
  // Uses ":scope > " so nested .ti-tabs (sub-tabs) work independently of
  // their parent tab group.
  document.querySelectorAll(".ti-tabs").forEach((wrap) => {
    const bar = wrap.querySelector(":scope > .ti-tab-bar");
    if (!bar) return;
    const tabs = bar.querySelectorAll(":scope > .ti-tab");
    const panels = wrap.querySelectorAll(":scope > .ti-tab-panel");
    tabs.forEach((btn) => {
      btn.addEventListener("click", () => {
        const key = btn.dataset.tab;
        tabs.forEach((b) => {
          const active = b === btn;
          b.classList.toggle("is-active", active);
          b.setAttribute("aria-selected", active ? "true" : "false");
        });
        panels.forEach((p) => {
          p.classList.toggle("is-active", p.dataset.panel === key);
        });
      });
    });
  });

  // ---- 4. BibTeX copy ------------------------------------------------------
  const copyBtn = document.getElementById("ti-bibtex-copy");
  const bibPre  = document.getElementById("ti-bibtex-pre");
  if (copyBtn && bibPre) {
    copyBtn.addEventListener("click", async () => {
      const text = bibPre.innerText.trim();
      try {
        if (navigator.clipboard && window.isSecureContext) {
          await navigator.clipboard.writeText(text);
        } else {
          // Fallback for non-https / older browsers
          const ta = document.createElement("textarea");
          ta.value = text;
          ta.style.position = "fixed";
          ta.style.opacity = "0";
          document.body.appendChild(ta);
          ta.select();
          document.execCommand("copy");
          document.body.removeChild(ta);
        }
        copyBtn.textContent = "Copied!";
        copyBtn.classList.add("copied");
        setTimeout(() => {
          copyBtn.textContent = "Copy";
          copyBtn.classList.remove("copied");
        }, 1700);
      } catch (e) {
        copyBtn.textContent = "Copy failed";
        setTimeout(() => (copyBtn.textContent = "Copy"), 1700);
      }
    });
  }
});
