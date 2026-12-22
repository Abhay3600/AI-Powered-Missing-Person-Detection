import { clearNode, emptyState } from "./ui.js";

const SVG_NS = "http://www.w3.org/2000/svg";

function svgEl(tag, attrs = null) {
  const el = document.createElementNS(SVG_NS, tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v !== undefined && v !== null) {
        el.setAttribute(k, String(v));
      }
    }
  }
  return el;
}

export function barChart(
  container,
  buckets,
  { labelFormatter = null, height = 220, emptyMessage = null } = {},
) {
  clearNode(container);
  container.classList.add("chart-container");

  if (!Array.isArray(buckets) || buckets.length === 0) {
    container.appendChild(
      emptyState(
        emptyMessage || "No detection data",
        "Activity will appear once detections are recorded.",
      ),
    );
    return;
  }

  const width = 640;
  const padTop = 16;
  const padRight = 16;
  const padBottom = 32;
  const padLeft = 40;
  const innerW = width - padLeft - padRight;
  const innerH = height - padTop - padBottom;

  const maxVal = Math.max(1, ...buckets.map((b) => Number(b.count || 0)));
  const svg = svgEl("svg", {
    viewBox: `0 0 ${width} ${height}`,
    class: "chart-svg",
    role: "img",
    "aria-label": "Detection count bar chart",
  });

  // Gridlines & Y labels (3 levels)
  const ticks = [0, Math.ceil(maxVal / 2), maxVal];
  const uniqueTicks = Array.from(new Set(ticks));
  for (const val of uniqueTicks) {
    const y = padTop + innerH - (val / maxVal) * innerH;
    svg.appendChild(svgEl("line", { x1: padLeft, y1: y, x2: width - padRight, y2: y, class: "chart-grid" }));
    const label = svgEl("text", { x: padLeft - 8, y: y + 4, "text-anchor": "end", class: "chart-label" });
    label.textContent = String(val);
    svg.appendChild(label);
  }

  const n = buckets.length;
  const slotW = innerW / n;
  const barW = Math.max(2, slotW * 0.72);
  const labelEvery = Math.max(1, Math.ceil(n / 7));
  const minLabelGap = 68;
  const plannedLabels = [];

  buckets.forEach((bucket, idx) => {
    const count = Math.max(0, Number(bucket.count || 0));
    const barH = count === 0 ? 1 : Math.max(2, (count / maxVal) * innerH);
    const x = padLeft + idx * slotW + (slotW - barW) / 2;
    const y = padTop + innerH - barH;
    const formattedLabel =
      typeof labelFormatter === "function" ? labelFormatter(bucket.bucket) : String(bucket.bucket || "");

    const rect = svgEl("rect", {
      x: x.toFixed(1),
      y: y.toFixed(1),
      width: barW.toFixed(1),
      height: barH.toFixed(1),
      rx: 2,
      class: "chart-bar",
      tabindex: 0,
      role: "listitem",
      "aria-label": `${formattedLabel}: ${count}`,
    });
    const title = svgEl("title");
    title.textContent = `${formattedLabel}: ${count}`;
    rect.appendChild(title);
    svg.appendChild(rect);

    const cx = x + barW / 2;
    if (idx === n - 1) {
      while (plannedLabels.length > 0 && cx - plannedLabels[plannedLabels.length - 1].cx < minLabelGap) {
        plannedLabels.pop();
      }
      plannedLabels.push({ cx, text: formattedLabel });
    } else if (idx % labelEvery === 0) {
      const prev = plannedLabels[plannedLabels.length - 1];
      if (!prev || cx - prev.cx >= minLabelGap) {
        plannedLabels.push({ cx, text: formattedLabel });
      }
    }
  });

  for (const lbl of plannedLabels) {
    const xLabel = svgEl("text", {
      x: lbl.cx.toFixed(1),
      y: height - 10,
      "text-anchor": "middle",
      class: "chart-label",
    });
    xLabel.textContent = lbl.text;
    svg.appendChild(xLabel);
  }

  container.appendChild(svg);

  const allZero = buckets.every((b) => Number(b.count || 0) <= 0);
  if (allZero && emptyMessage) {
    container.appendChild(emptyState(emptyMessage, "Activity will appear once detections are recorded."));
  }
}
