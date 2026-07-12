/*
 * Copyright (c) 2026 Aditya Gupta. All rights reserved.
 * Shared for academic evaluation only - see LICENSE for terms.
 */

// Small vanilla-JS front-end. It just calls the REST API and renders the results.
// No framework or build step - keeps the demo easy to run and read.

// --- Tab switching ---
const tabButtons = document.querySelectorAll(".tabs button");
const panels = document.querySelectorAll(".tab-panel");

tabButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.tab;
    tabButtons.forEach((b) => b.classList.toggle("active", b === btn));
    panels.forEach((p) => p.classList.toggle("active", p.id === target));
    // Load data lazily when a tab is first opened.
    if (target === "categories") loadCategories();
    if (target === "people") loadPeople();
    if (target === "duplicates") loadDuplicates();
  });
});

// Build a small image card that links to the thumbnail endpoint.
function imageCard(image, caption) {
  const text = caption || image.category || image.filename;
  return `
    <div class="card">
      <img src="/images/${image.id}/thumbnail" alt="${image.filename}" loading="lazy" />
      <div class="caption">${text}</div>
    </div>`;
}

// --- Search ---
document.getElementById("search-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const q = document.getElementById("search-input").value.trim();
  if (!q) return;
  const res = await fetch(`/search?q=${encodeURIComponent(q)}`);
  const data = await res.json();
  const container = document.getElementById("search-results");
  container.innerHTML = data.results.length
    ? data.results
        .map((r) => imageCard(r.image, `${r.image.category} (${r.score})`))
        .join("")
    : "<p>No matches found.</p>";
});

// --- Categories ---
async function loadCategories() {
  const res = await fetch("/categories");
  const cats = await res.json();
  const list = document.getElementById("category-list");
  list.innerHTML = cats
    .map((c) => `<span class="chip" data-cat="${c.category}">${c.category} (${c.count})</span>`)
    .join("");

  list.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => showCategory(chip.dataset.cat));
  });
}

async function showCategory(category) {
  const res = await fetch(`/images?category=${encodeURIComponent(category)}`);
  const data = await res.json();
  document.getElementById("category-results").innerHTML = data.items
    .map((img) => imageCard(img))
    .join("");
}

// --- People ---
async function loadPeople() {
  const res = await fetch("/people");
  const people = await res.json();
  const container = document.getElementById("people-list");
  container.innerHTML = people.length
    ? people
        .map(
          (p) => `
      <div class="card">
        <img src="/images/${p.sample_image_id}/thumbnail" alt="${p.name}" loading="lazy" />
        <div class="caption"><span class="person-name">${p.name}</span><br/>${p.photo_count} photo(s)</div>
      </div>`
        )
        .join("")
    : "<p>No people grouped yet.</p>";
}

// --- Duplicates ---
async function loadDuplicates() {
  const res = await fetch("/duplicates");
  const groups = await res.json();
  const container = document.getElementById("duplicate-list");
  if (!groups.length) {
    container.innerHTML = "<p>No duplicates found.</p>";
    return;
  }
  container.innerHTML = groups
    .map(
      (g) => `
    <div class="dup-group">
      <h3>Group #${g.group_id} &mdash; ${g.members.length} images</h3>
      <div class="grid">
        ${g.members
          .map(
            (m) =>
              imageCard(
                { id: m.id, filename: m.filename },
                `${m.filename} <span class="badge ${m.is_exact ? "" : "near"}">${
                  m.is_exact ? "exact" : "near"
                }</span>`
              )
          )
          .join("")}
      </div>
    </div>`
    )
    .join("");
}

// --- Ingest ---
document.getElementById("ingest-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const path = document.getElementById("ingest-path").value.trim();
  const status = document.getElementById("ingest-status");
  const res = await fetch("/ingest/local", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path }),
  });
  if (!res.ok) {
    status.textContent = "Error: " + (await res.text());
    return;
  }
  const job = await res.json();
  status.textContent = `Started job #${job.id}. Photos are processing in the background - check the other tabs shortly.`;
});
