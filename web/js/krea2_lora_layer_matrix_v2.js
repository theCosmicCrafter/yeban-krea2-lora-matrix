import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const FUNCTIONAL_LOADER_V2 = "Krea2LoraFunctionalMatrixLoaderV2";
const FUNCTIONAL_POST_V3 = "Krea2LoraFunctionalMatrixPostAdjusterV3";
const FUNCTIONAL_TEST_CONTROLLER_V1 = "Krea2LoraFunctionalMatrixTestControllerV1";
const EXTENSION = "yeban.Krea2LoraLayerMatrixV2";
const SEGMENT_VERSION = "krea2_dit_blocks_0_27_v1";
const PAD = 10;
const COLORS = ["#7fa7ff", "#a8cf45", "#f47b20", "#b889ff", "#55c7d9", "#ff6f91", "#d7b84b", "#55c98b"];
const TXTFUSION_MODES = ["average", "off", "full"];
const TXTFUSION_LABELS = { average: "Auto avg", off: "Off", full: "Full" };
const POST_SCALE_STATE_PROPERTY = "krea2_matrix_post_group_scales";
const FUNCTIONAL_POST_STATE_PROPERTY = "krea2_functional_post_group_scales_v3";
const EXECUTION_STATE_PROPERTY = "krea2_functional_last_execution";
const EDITOR_STATE_PROPERTY = "krea2_functional_matrix_editor_v2";
const PRESET_STATE_PROPERTY = "krea2_functional_matrix_presets_v2";
const ENERGY_STATE_PROPERTY = "krea2_lora_energy_analysis_v1";
const TEST_CONTROLLER_STATE_PROPERTY = "krea2_matrix_test_controller_v1";
const MATRIX_MODE_WEIGHTED_MIX = "weighted_mix";
const LAYERS = [
  "Composition, layout", "Poses, object shapes", "Image layering", "Body, clothing, outlines",
  "Dominant palette", "Clothing, accessories", "Face, hands, local parts", "Style, shading, mood",
  "Patterns, hair, texture", "Small details, image feel", "Contours, ornaments, details", "Sharpness, grain",
];
const FUNCTIONAL_AREAS = [
  { name: "Composition & Form", segments: [0, 1], blocks: "blocks 0-3" },
  { name: "Subject Features", segments: [2, 3], blocks: "blocks 4-7" },
  { name: "Style & Brushwork", segments: [4, 5], blocks: "blocks 8-11" },
  { name: "Color & Lighting", segments: [6, 7], blocks: "blocks 12-15" },
  { name: "Material & Texture", segments: [8, 9], blocks: "blocks 16-20" },
  { name: "Detail Quality", segments: [10, 11], blocks: "blocks 21-27" },
];
const FUNCTIONAL_LAYERS = FUNCTIONAL_AREAS.map(area => area.name);
const DEFAULT_GROUP = { id: "photography", title: "Photography", loras: [] };
// Total-column warning thresholds: stacking many LoRAs on one segment burns it.
const TOTAL_WARN = 2.5;
const TOTAL_DANGER = 4.0;
const MATRIX_COLUMNS_PER_ROW = 4;
const MATRIX_CELL_ROW_STEP = 29;
const DEAD_FILL = "#242424";
const DEAD_STROKE = "#3a3a3a";
const DEAD_TEXT = "#5a5a5a";
const HATCH_COLOR = "#4a4a4a";
let loraNames = [];
// lora file name -> { alive: bool[12], blocks: number[], pending?: true, error?: string }
const coverageCache = new Map();
const energyCache = new Map();
let coveragePending = new Set();
let coverageTimer = null;

function coverageOf(name) {
  return name ? coverageCache.get(name) : null;
}
function compactEnergyResult(result) {
  if (!(result && typeof result === "object")) return { ok: false, error: "No response" };
  return {
    ok: result.ok === true,
    error: result.error || "",
    analysis_version: Number(result.analysis_version || 2),
    structural_semantics: result.structural_semantics || "delta_energy_not_visual_semantics",
    fingerprint: result.fingerprint || null,
    cache_hit: result.cache_hit === true,
    functional_areas: Array.isArray(result.functional_areas)
      ? result.functional_areas.map(area => ({
          index: Number(area.index || 0),
          name: String(area.name || ""),
          blocks: Array.isArray(area.blocks) ? [...area.blocks] : [],
          energy_percent: Number(area.energy_percent || 0),
          mean_block_relative: Number(area.mean_block_relative || 0),
        }))
      : [],
    txtfusion: {
      pair_count: Number(result.txtfusion?.pair_count || 0),
      energy_share_percent: Number(result.txtfusion?.energy_share_percent || 0),
      has_effective_delta: result.txtfusion?.has_effective_delta === true,
    },
  };
}
function storedEnergy(node, name) {
  if (!name) return null;
  const stored = node?.properties?.[ENERGY_STATE_PROPERTY]?.loras?.[name];
  return stored || energyCache.get(name) || null;
}
function functionalEnergyPercent(node, item, layer) {
  const info = storedEnergy(node, item?.lora);
  const area = info?.ok ? info.functional_areas?.[layer] : null;
  const value = Number(area?.energy_percent);
  return Number.isFinite(value) ? Math.max(0, value) : null;
}
function energyStatusFromProperties(node) {
  const stored = node?.properties?.[ENERGY_STATE_PROPERTY];
  const entries = Object.values(stored?.loras || {});
  const success = entries.filter(item => item?.ok).length;
  if (!entries.length) return "Structural energy: not analyzed";
  return `Structural energy: recorded ${success}/${entries.length}`;
}
// A segment is dead when we know the coverage AND that segment has no patch.
// Unknown coverage must never grey a cell out - fail open, not closed.
function segmentDead(name, layer, functional = false) {
  const info = coverageOf(name);
  if (!(info && info.ok && Array.isArray(info.alive))) return false;
  if (!functional) return info.alive[layer] === false;
  const segments = FUNCTIONAL_AREAS[layer]?.segments || [];
  return segments.length > 0 && segments.every(index => info.alive[index] === false);
}
function requestCoverage(names) {
  const wanted = (Array.isArray(names) ? names : [names]).filter(n => n && !coverageCache.has(n));
  if (!wanted.length) return;
  for (const name of wanted) coveragePending.add(name);
  clearTimeout(coverageTimer);
  coverageTimer = setTimeout(async () => {
    const batch = [...coveragePending];
    coveragePending = new Set();
    if (!batch.length) return;
    try {
      const response = await api.fetchApi("/yeban/krea2_lora_coverage", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ loras: batch }),
      });
      const data = await response.json();
      for (const name of batch) coverageCache.set(name, data?.coverage?.[name] || { ok: false, error: "No response" });
    } catch (error) {
      console.error(`[${EXTENSION}] coverage`, error);
      // Cache the failure so we do not hammer the endpoint on every repaint.
      for (const name of batch) coverageCache.set(name, { ok: false, error: String(error) });
    }
    app.canvas?.setDirty?.(true, true);
  }, 60);
}
// What the txtfusion (diffusion_model.txtfusion.*) patches are actually
// multiplied by.  Mirrors _txtfusion_multiplier in krea2_lora_layer_matrix_v2.py.
function txtfusionMultiplier(item) {
  const mode = normalizeTxtfusionMode(item?.txtfusion_mode);
  if (mode === "off") return 0;
  if (mode === "full") return 1;
  const weights = Array.isArray(item?.functional_weights)
    ? expandFunctionalWeights(item.functional_weights)
    : normalizeWeights(item?.layer_weights);
  return weights.reduce((sum, value) => sum + value, 0) / LAYERS.length;
}
async function analyzeMatrixEnergy(node) {
  if (node.energyAnalysisRunning) return;
  const names = [...new Set(
    (node.matrixGroups || []).flatMap(group => (group.loras || []).map(item => item.lora)).filter(Boolean),
  )];
  if (!names.length) {
    node.energyAnalysisStatus = "Structural energy: no LoRA to analyze";
    node.setDirtyCanvas?.(true, true);
    return;
  }
  node.energyAnalysisRunning = true;
  node.energyAnalysisStatus = `Structural energy: analyzing 0/${names.length}`;
  node.setDirtyCanvas?.(true, true);
  try {
    const response = await api.fetchApi("/yeban/krea2_lora_energy", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ loras: names }),
    });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const payload = await response.json();
    const results = {};
    let success = 0;
    for (const name of names) {
      const compact = compactEnergyResult(payload?.energy?.[name]);
      results[name] = compact;
      energyCache.set(name, compact);
      if (compact.ok) success += 1;
    }
    node.properties ||= {};
    node.properties[ENERGY_STATE_PROPERTY] = {
      version: 2,
      analyzed_at: new Date().toISOString(),
      semantics: "structural_delta_energy_not_visual_semantics",
      loras: results,
    };

    const failed = names.length - success;
    const failureText = failed ? ` · failed ${failed}` : "";
    node.energyAnalysisStatus = `Structural energy: done ${success}/${names.length}${failureText}`;
  } catch (error) {
    console.error(`[${EXTENSION}] energy analysis`, error);
    node.energyAnalysisStatus = `Structural energy: analysis failed · ${String(error?.message || error)}`;
  } finally {
    node.energyAnalysisRunning = false;
    node.setDirtyCanvas?.(true, true);
  }
}
let lastCanvasPointerEvent = null;
window.addEventListener("pointerdown", event => { if (event.button === 2) lastCanvasPointerEvent = event; }, true);

const clone = value => JSON.parse(JSON.stringify(value));
const inside = (pos, box) => box && pos[0] >= box[0] && pos[0] <= box[0] + box[2] && pos[1] >= box[1] && pos[1] <= box[1] + box[3];
const text = (ctx, value, x, y, align = "left") => { ctx.textAlign = align; ctx.fillText(String(value), x, y); };
function editorState(node) {
  node.properties ||= {};
  const raw = node.properties[EDITOR_STATE_PROPERTY];
  const state = raw && typeof raw === "object" ? raw : {};
  state.version = 1;
  state.locked_rows = state.locked_rows && typeof state.locked_rows === "object" ? state.locked_rows : {};
  state.locked_columns = state.locked_columns && typeof state.locked_columns === "object" ? state.locked_columns : {};
  state.solo = state.solo && typeof state.solo === "object" ? state.solo : null;
  state.clipboard = state.clipboard && typeof state.clipboard === "object" ? state.clipboard : null;
  state.undo = state.undo && typeof state.undo === "object" ? state.undo : null;
  node.properties[EDITOR_STATE_PROPERTY] = state;
  return state;
}
function matrixItemKey(group, item) { return `${group.id}::${item.id}`; }
function matrixRowKey(group, layer) { return `${group.id}::${layer}`; }
function captureOnStates(node) {
  const values = {};
  for (const group of node.matrixGroups || []) for (const item of group.loras || []) values[matrixItemKey(group, item)] = item.on !== false;
  return values;
}
function restoreOnStates(node, values) {
  for (const group of node.matrixGroups || []) for (const item of group.loras || []) {
    const key = matrixItemKey(group, item);
    if (key in (values || {})) item.on = values[key] !== false;
  }
}
function isSoloTarget(node, group, item) {
  const solo = editorState(node).solo;
  return solo?.group_id === group.id && solo?.lora_id === item.id;
}
function exitMatrixSolo(node) {
  const state = editorState(node);
  if (!state.solo) return false;
  restoreOnStates(node, state.solo.backup || {});
  state.solo = null;
  node.setDirtyCanvas?.(true, true);
  return true;
}
function toggleMatrixSolo(node, group, item) {
  const state = editorState(node);
  if (isSoloTarget(node, group, item)) { exitMatrixSolo(node); return; }
  const backup = state.solo?.backup || captureOnStates(node);
  if (state.solo) restoreOnStates(node, backup);
  for (const candidateGroup of node.matrixGroups || []) for (const candidate of candidateGroup.loras || []) candidate.on = candidate === item;
  state.solo = { group_id: group.id, lora_id: item.id, backup };
  node.setDirtyCanvas?.(true, true);
}
function toggleMatrixMute(node, item) {
  exitMatrixSolo(node);
  item.on = !item.on;
  node.setDirtyCanvas?.(true, true);
}
function isRowLocked(node, group, layer) { return editorState(node).locked_rows[matrixRowKey(group, layer)] === true; }
function isColumnLocked(node, group, item) { return editorState(node).locked_columns[matrixItemKey(group, item)] === true; }
function isCellLocked(node, group, item, layer) { return isRowLocked(node, group, layer) || isColumnLocked(node, group, item); }
function toggleRowLock(node, group, layer) {
  const locks = editorState(node).locked_rows, key = matrixRowKey(group, layer);
  if (locks[key]) delete locks[key]; else locks[key] = true;
  node.setDirtyCanvas?.(true, true);
}
function toggleColumnLock(node, group, item) {
  const locks = editorState(node).locked_columns, key = matrixItemKey(group, item);
  if (locks[key]) delete locks[key]; else locks[key] = true;
  node.setDirtyCanvas?.(true, true);
}
function unlockAllMatrix(node) {
  const state = editorState(node);
  state.locked_rows = {};
  state.locked_columns = {};
  node.setDirtyCanvas?.(true, true);
}
function pushMatrixUndo(node, label) {
  editorState(node).undo = { label: String(label || "matrix operation"), groups: clone(node.matrixGroups || []) };
}
function restoreMatrixUndo(node) {
  const state = editorState(node), undo = state.undo;
  if (!undo?.groups) return false;
  node.matrixGroups = normalizeGroups({ groups: clone(undo.groups) }, true);
  state.undo = null;
  state.solo = null;
  rebuildLoader(node);
  return true;
}
function copyMatrixRow(node, group, layer) {
  editorState(node).clipboard = {
    kind: "row",
    source_group_id: group.id,
    source_layer: layer,
    values: (group.loras || []).map((item, index) => ({ id: item.id, index, value: Number(weightsFor(item, true)?.[layer] || 0) })),
  };
}
function pasteMatrixRow(node, group, layer) {
  const clipboard = editorState(node).clipboard;
  if (clipboard?.kind !== "row") { alert("No zone-row weights in the clipboard."); return; }
  pushMatrixUndo(node, `Paste ${FUNCTIONAL_LAYERS[layer]}`);
  const byId = new Map((clipboard.values || []).map(value => [value.id, value]));
  for (const [index, item] of (group.loras || []).entries()) {
    if (isCellLocked(node, group, item, layer)) continue;
    const source = byId.get(item.id) || clipboard.values?.[index];
    if (source) item.functional_weights[layer] = Number(source.value || 0);
  }
  node.setDirtyCanvas?.(true, true);
}
function copyMatrixColumn(node, group, item) {
  editorState(node).clipboard = { kind: "column", values: [...normalizeFunctionalWeights(item.functional_weights)], source_lora_id: item.id };
}
function pasteMatrixColumn(node, group, item) {
  const clipboard = editorState(node).clipboard;
  if (clipboard?.kind !== "column") { alert("No LoRA column weights in the clipboard."); return; }
  pushMatrixUndo(node, `Paste column ${labelFor(item.visual_index)}`);
  for (let layer = 0; layer < FUNCTIONAL_LAYERS.length; layer += 1) {
    if (!isCellLocked(node, group, item, layer)) item.functional_weights[layer] = Number(clipboard.values?.[layer] || 0);
  }
  node.setDirtyCanvas?.(true, true);
}
function clearMatrixRow(node, group, layer) {
  pushMatrixUndo(node, `Clear ${FUNCTIONAL_LAYERS[layer]}`);
  for (const item of group.loras || []) if (!isCellLocked(node, group, item, layer)) item.functional_weights[layer] = 0;
  node.setDirtyCanvas?.(true, true);
}
function clearMatrixColumn(node, group, item) {
  pushMatrixUndo(node, `Clear column ${labelFor(item.visual_index)}`);
  for (let layer = 0; layer < FUNCTIONAL_LAYERS.length; layer += 1) if (!isCellLocked(node, group, item, layer)) item.functional_weights[layer] = 0;
  node.setDirtyCanvas?.(true, true);
}
function clearUnlockedMatrix(node) {
  pushMatrixUndo(node, "Clear all unlocked cells");
  for (const group of node.matrixGroups || []) for (const item of group.loras || []) for (let layer = 0; layer < FUNCTIONAL_LAYERS.length; layer += 1) {
    if (!isCellLocked(node, group, item, layer)) item.functional_weights[layer] = 0;
  }
  node.setDirtyCanvas?.(true, true);
}
function isolateMatrixCell(node, group, item, layer) {
  const locked = (node.matrixGroups || []).some(candidateGroup => (candidateGroup.loras || []).some(candidate =>
    Array.from({ length: FUNCTIONAL_LAYERS.length }, (_, index) => index).some(index => isCellLocked(node, candidateGroup, candidate, index))
  ));
  if (locked) { alert("Some rows or columns are locked. Unlock them before running single-LoRA / single-zone isolation."); return; }
  pushMatrixUndo(node, `${labelFor(item.visual_index)} · ${FUNCTIONAL_LAYERS[layer]} isolate`);
  const state = editorState(node);
  const backup = state.solo?.backup || captureOnStates(node);
  for (const candidateGroup of node.matrixGroups || []) for (const candidate of candidateGroup.loras || []) candidate.on = candidate === item;
  state.solo = { group_id: group.id, lora_id: item.id, backup };
  item.functional_weights = Array(FUNCTIONAL_LAYERS.length).fill(0);
  item.functional_weights[layer] = 1;
  node.setDirtyCanvas?.(true, true);
}
function presetStore(node) {
  node.properties ||= {};
  const raw = node.properties[PRESET_STATE_PROPERTY];
  const store = raw && typeof raw === "object" ? raw : {};
  store.version = 1;
  store.items = Array.isArray(store.items) ? store.items : [];
  node.properties[PRESET_STATE_PROPERTY] = store;
  return store;
}
function saveMatrixPreset(node, event) {
  app.canvas.prompt("Preset name", `Matrix preset ${presetStore(node).items.length + 1}`, value => {
    const name = String(value || "").trim();
    if (!name) return;
    const store = presetStore(node);
    const preset = { name, saved_at: new Date().toISOString(), groups: clone(node.matrixGroups || []) };
    const index = store.items.findIndex(item => item.name === name);
    if (index >= 0) store.items[index] = preset; else store.items.push(preset);
    node.setDirtyCanvas?.(true, true);
  }, event);
}
function loadMatrixPreset(node, preset) {
  if (!preset?.groups) return;
  pushMatrixUndo(node, `Load preset ${preset.name}`);
  node.matrixGroups = normalizeGroups({ groups: clone(preset.groups) }, true);
  editorState(node).solo = null;
  rebuildLoader(node);
}
function deleteMatrixPreset(node, preset) {
  const store = presetStore(node);
  store.items = store.items.filter(item => item !== preset);
  node.setDirtyCanvas?.(true, true);
}
function groupActivity(group, functional = true) {
  const items = (group.loras || []).filter(item => item.lora);
  const active = items.filter(item => item.on !== false && Number(item.strength || 0) !== 0 && weightsFor(item, functional).some(value => Number(value || 0) !== 0));
  return { active: active.length, total: items.length, enabled: active.length > 0 };
}
function sanitizeEditorState(node) {
  const state = editorState(node);
  const columnKeys = new Set();
  const rowKeys = new Set();
  for (const group of node.matrixGroups || []) {
    for (const item of group.loras || []) columnKeys.add(matrixItemKey(group, item));
    for (let layer = 0; layer < FUNCTIONAL_LAYERS.length; layer += 1) rowKeys.add(matrixRowKey(group, layer));
  }
  state.locked_columns = Object.fromEntries(Object.entries(state.locked_columns).filter(([key, value]) => value === true && columnKeys.has(key)));
  state.locked_rows = Object.fromEntries(Object.entries(state.locked_rows).filter(([key, value]) => value === true && rowKeys.has(key)));
  if (state.solo && !columnKeys.has(`${state.solo.group_id}::${state.solo.lora_id}`)) state.solo = null;
  return state;
}
function rect(ctx, x, y, w, h, r = 5) { ctx.beginPath(); ctx.roundRect ? ctx.roundRect(x, y, w, h, r) : ctx.rect(x, y, w, h); ctx.fill(); ctx.stroke(); }
// Diagonal hatching for cells the LoRA cannot affect at all.
function hatch(ctx, x, y, w, h, step = 6) {
  ctx.save();
  ctx.beginPath();
  ctx.rect(x, y, w, h);
  ctx.clip();
  ctx.strokeStyle = HATCH_COLOR;
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let offset = -h; offset < w; offset += step) {
    ctx.moveTo(x + offset, y + h);
    ctx.lineTo(x + offset + h, y);
  }
  ctx.stroke();
  ctx.restore();
}
function fit(ctx, value, width) { let out = String(value || "No LoRA selected").split(/[\\/]/).pop(); while (out.length > 4 && ctx.measureText(out).width > width) out = out.slice(0, -1); return String(value || "").split(/[\\/]/).pop() === out ? out : `${out}...`; }
function labelFor(index) { let value = Math.max(0, Number(index) || 0), out = ""; do { out = String.fromCharCode(65 + (value % 26)) + out; value = Math.floor(value / 26) - 1; } while (value >= 0); return out; }
function colorFor(lora) { return COLORS[(Number(lora?.visual_index) || 0) % COLORS.length]; }
function normalizeWeights(value) { return LAYERS.map((_, index) => Math.max(0, Math.min(10, Number(value?.[index] ?? 1) || 0))); }
function normalizeFunctionalWeights(value) { return FUNCTIONAL_LAYERS.map((_, index) => Math.max(0, Math.min(10, Number(value?.[index] ?? 1) || 0))); }
function expandFunctionalWeights(value) {
  const functional = normalizeFunctionalWeights(value);
  const expanded = Array(LAYERS.length).fill(1);
  for (const [areaIndex, area] of FUNCTIONAL_AREAS.entries()) {
    for (const segmentIndex of area.segments) expanded[segmentIndex] = functional[areaIndex];
  }
  return expanded;
}
function layersFor(functional) { return functional ? FUNCTIONAL_LAYERS : LAYERS; }
function weightsFor(item, functional) { return functional ? item.functional_weights : item.layer_weights; }
function safeId(value, fallback) { return String(value || fallback).replace(/[^a-zA-Z0-9_-]/g, "_") || fallback; }
function normalizeTxtfusionMode(value) { return TXTFUSION_MODES.includes(String(value || "").toLowerCase()) ? String(value).toLowerCase() : "average"; }
function configNumber(value) { return (Number(value) || 0).toFixed(6); }
function functionalConfigPayload(node) {
  return {
    matrix_mode: MATRIX_MODE_WEIGHTED_MIX,
    groups: (node.matrixGroups || []).map(group => ({
      id: group.id || "",
      title: group.title || "",
      loras: (group.loras || []).map(item => ({
        id: item.id || "",
        visual_index: Math.trunc(Number(item.visual_index) || 0),
        on: item.on !== false,
        lora: item.lora || "",
        strength: configNumber(item.strength),
        txtfusion_mode: normalizeTxtfusionMode(item.txtfusion_mode),
        functional_weights: normalizeFunctionalWeights(item.functional_weights).map(configNumber),
      })),
    })),
  };
}
function functionalConfigHash(node) {
  const bytes = new TextEncoder().encode(JSON.stringify(functionalConfigPayload(node)));
  let value = 0x811c9dc5;
  for (const byte of bytes) { value ^= byte; value = Math.imul(value, 0x01000193) >>> 0; }
  return value.toString(16).padStart(8, "0");
}
async function getLoras(force = false) {
  if (loraNames.length && !force) return loraNames;
  try {
    const response = await api.fetchApi(`/object_info?krea2_matrix_loras=${Date.now()}`, { cache: "no-store" });
    const info = await response.json();
    loraNames = [info?.LoraLoaderModelOnly?.input?.required?.lora_name?.[0], info?.LoraLoader?.input?.required?.lora_name?.[0]].find(Array.isArray)?.filter(Boolean) || [];
  } catch (error) { console.error(`[${EXTENSION}]`, error); }
  return loraNames;
}
function chooseLora(event, callback) {
  getLoras().then(items => {
    if (!items.length) { alert("No LoRA list received"); return; }
    new LiteGraph.ContextMenu(items, { event, title: "Select LoRA", className: "dark", callback: value => typeof value === "string" && callback(value) });
  });
}
function nextVisualIndex(group) {
  const used = new Set((group.loras || []).map(item => Number(item.visual_index) || 0));
  let index = 0; while (used.has(index)) index += 1; return index;
}
function renumberLoras(group) {
  for (const [index, item] of (group.loras || []).entries()) item.visual_index = index;
}
function normalizeLora(raw = {}, index = 0, functional = false) {
  const item = {
    id: safeId(raw.id, `lora_${index + 1}`),
    visual_index: Number.isInteger(Number(raw.visual_index)) ? Math.max(0, Number(raw.visual_index)) : index,
    on: raw.on !== false,
    lora: raw.lora || null,
    strength: Math.max(0, Number(raw.strength ?? 1) || 0),
    txtfusion_mode: normalizeTxtfusionMode(raw.txtfusion_mode),
  };
  if (functional) item.functional_weights = normalizeFunctionalWeights(raw.functional_weights);
  else item.layer_weights = normalizeWeights(raw.layer_weights);
  return item;
}
function normalizeGroups(value, functional = false) {
  const fallback = functional
    ? { id: "functional", title: "LoRA Effect Matrix", loras: [] }
    : DEFAULT_GROUP;
  const source = Array.isArray(value?.groups) && value.groups.length ? value.groups : [fallback];
  const seen = new Set();
  return source.map((group, index) => ({
    id: safeId(group?.id, `group_${index + 1}`),
    title: String(group?.title || `Group ${index + 1}`),
    loras: (Array.isArray(group?.loras) ? group.loras : []).map((item, loraIndex) => normalizeLora(item, loraIndex, functional)),
  })).filter(group => !seen.has(group.id) && seen.add(group.id));
}
function renameGroup(node, group, event) {
  app.canvas.prompt("Group name", group.title, value => {
    if (String(value || "").trim()) {
      group.title = String(value).trim();
      rebuildLoader(node);
    }
  }, event);
}
function groupMenuItems(node, group) {
  const index = node.matrixGroups.indexOf(group);
  const items = [{ content: "Rename", callback: () => renameGroup(node, group) }];
  if (node.functionalMatrixV2) {
    items.push(
      null,
      { content: "Enable all", callback: () => { exitMatrixSolo(node); for (const item of group.loras || []) item.on = true; node.setDirtyCanvas?.(true, true); } },
      { content: "Mute all", callback: () => { exitMatrixSolo(node); for (const item of group.loras || []) item.on = false; node.setDirtyCanvas?.(true, true); } },
      { content: "Clear unlocked cells in this group", callback: () => {
        pushMatrixUndo(node, `Clear ${group.title}`);
        for (const item of group.loras || []) for (let layer = 0; layer < FUNCTIONAL_LAYERS.length; layer += 1) if (!isCellLocked(node, group, item, layer)) item.functional_weights[layer] = 0;
        node.setDirtyCanvas?.(true, true);
      } },
    );
  }
  if (index > 0) items.push({ content: "Delete group", callback: () => { exitMatrixSolo(node); node.matrixGroups = node.matrixGroups.filter(item => item !== group); rebuildLoader(node); } });
  items.push(null, { content: "LoRA memory cache...", callback: (value, options, event) => void showLoraCacheMenu(event) });
  return items;
}
// LoRA state_dicts stay cached for the life of the ComfyUI process, so a long
// session with several maxrank256 files holds on to multiple GB.  No automatic
// eviction: dropping a file you still use costs a slow re-read from disk.
async function showLoraCacheMenu(event) {
  let stats = null;
  try {
    stats = await (await api.fetchApi("/yeban/krea2_lora_cache")).json();
  } catch (error) {
    console.error(`[${EXTENSION}] cache stats`, error);
  }
  const items = stats
    ? [
        { content: `Cached ${stats.files} LoRA(s) (${stats.tensors} tensors)`, disabled: true },
        ...(stats.names || []).slice(0, 12).map(name => ({ content: `  ${name}`, disabled: true })),
        null,
        {
          content: stats.files ? "Clear LoRA cache" : "Cache is already empty",
          disabled: !stats.files,
          callback: async () => {
            try {
              const result = await (await api.fetchApi("/yeban/krea2_lora_cache_clear", { method: "POST" })).json();
              console.log(`[${EXTENSION}] cleared ${result?.before?.files || 0} cached LoRA(s)`);
            } catch (error) {
              console.error(`[${EXTENSION}] cache clear`, error);
            }
          },
        },
      ]
    : [{ content: "Cannot read cache state", disabled: true }];
  new LiteGraph.ContextMenu(items, { event, title: "LoRA Memory Cache", className: "dark" });
}
function txtfusionMenuItems(node, item) {
  return TXTFUSION_MODES.map(mode => {
    const preview = txtfusionMultiplier({ ...item, txtfusion_mode: mode });
    return {
      content: `${item.txtfusion_mode === mode ? "✓ " : ""}${TXTFUSION_LABELS[mode]} (x${preview.toFixed(2)})`,
      callback: () => { item.txtfusion_mode = mode; node.setDirtyCanvas?.(true, true); },
    };
  });
}
function promptCellValue(node, group, item, layer, event) {
  const functional = node.functionalMatrix === true;
  const layers = layersFor(functional);
  const weights = weightsFor(item, functional);
  if (node.functionalMatrixV2 && isCellLocked(node, group, item, layer)) {
    alert("This cell belongs to a locked zone row or LoRA column. Unlock it first.");
    return;
  }
  app.canvas.prompt(`${layers[layer]} · ${labelFor(item.visual_index)} assignment weight`, weights[layer], value => {
    const n = Number(value);
    if (Number.isFinite(n)) {
      weights[layer] = Math.max(0, Math.min(10, n));
      node.setDirtyCanvas?.(true, true);
    }
  }, event);
}
function loraMenuItems(node, group, item) {
  const rows = group.loras || [];
  const index = rows.indexOf(item);
  const move = offset => {
    const other = rows[index + offset];
    if (!other) return;
    [rows[index], rows[index + offset]] = [rows[index + offset], rows[index]];
    renumberLoras(group);
    rebuildLoader(node);
  };
  const info = coverageOf(item.lora);
  const coverageLines = [];
  if (info?.ok) {
    const functional = node.functionalMatrix === true;
    const layers = layersFor(functional);
    const deadSegments = layers.map((name, i) => (segmentDead(item.lora, i, functional) ? name : null)).filter(Boolean);
    coverageLines.push({ content: `Trained ${info.blocks?.length || 0}/28 blocks`, disabled: true });
    coverageLines.push({
      content: deadSegments.length ? `Zones without weights: ${deadSegments.join(", ")}` : `All ${layers.length} zones are live`,
      disabled: true,
    });
    if (info.txtfusion_keys) coverageLines.push({ content: `${info.txtfusion_keys} txtfusion key(s) (driven by TextFusion mode)`, disabled: true });
    coverageLines.push(null);
  } else if (info && !info.ok) {
    coverageLines.push({ content: `Coverage unavailable: ${info.error || "unknown"}`, disabled: true }, null);
  }
  return [
    ...coverageLines,
    ...(node.functionalMatrixV2 ? [
      { content: isSoloTarget(node, group, item) ? "Exit Solo" : "Solo (enable only this LoRA)", callback: () => toggleMatrixSolo(node, group, item) },
      { content: item.on === false ? "Unmute" : "Mute", callback: () => toggleMatrixMute(node, item) },
      null,
      { content: "Copy this LoRA column", callback: () => copyMatrixColumn(node, group, item) },
      { content: "Paste into this LoRA column", callback: () => pasteMatrixColumn(node, group, item) },
      { content: "Clear this LoRA column", callback: () => clearMatrixColumn(node, group, item) },
      { content: isColumnLocked(node, group, item) ? "Unlock this LoRA column" : "Lock this LoRA column", callback: () => toggleColumnLock(node, group, item) },
    ] : [
      { content: item.on === false ? "On" : "Off", callback: () => { item.on = !item.on; node.setDirtyCanvas?.(true, true); } },
    ]),
    { content: "Move up", disabled: index <= 0, callback: () => move(-1) },
    { content: "Move down", disabled: index < 0 || index >= rows.length - 1, callback: () => move(1) },
    null,
    ...txtfusionMenuItems(node, item).map(entry => ({ ...entry, content: `TextFusion: ${entry.content}` })),
    null,
    { content: "Delete LoRA", callback: () => { exitMatrixSolo(node); group.loras = rows.filter(row => row !== item); renumberLoras(group); rebuildLoader(node); } },
  ];
}

function areaInfoLine(layer) {
  const area = FUNCTIONAL_AREAS[layer];
  return `${area.name}: physical segments ${area.segments.map(index => index + 1).join("-")}, ${area.blocks}`;
}
function rowMenuItems(node, group, layer) {
  const locked = isRowLocked(node, group, layer);
  return [
    { content: areaInfoLine(layer), disabled: true },
    { content: "Zone names are empirical tendencies, not official semantics", disabled: true },
    null,
    { content: "Copy this zone row", callback: () => copyMatrixRow(node, group, layer) },
    { content: "Paste into this zone row", callback: () => pasteMatrixRow(node, group, layer) },
    { content: "Clear this zone row", callback: () => clearMatrixRow(node, group, layer) },
    { content: locked ? "Unlock this zone row" : "Lock this zone row", callback: () => toggleRowLock(node, group, layer) },
  ];
}
function cellMenuItems(node, group, item, layer, event) {
  const dead = segmentDead(item.lora, layer, true);
  const info = coverageOf(item.lora);
  const rows = [
    { content: `${FUNCTIONAL_LAYERS[layer]} · ${labelFor(item.visual_index)} = ${Number(item.functional_weights?.[layer] || 0).toFixed(2)}`, disabled: true },
    { content: areaInfoLine(layer), disabled: true },
  ];
  if (dead) {
    rows.push(
      { content: "No usable weights detected for this LoRA in this zone", disabled: true },
      { content: `Trained blocks: ${Array.isArray(info?.blocks) ? info.blocks.join(", ") : "unknown"}`, disabled: true },
    );
  }
  rows.push(
    null,
    { content: isCellLocked(node, group, item, layer) ? "Edit value (currently locked)" : "Edit value", disabled: isCellLocked(node, group, item, layer), callback: () => promptCellValue(node, group, item, layer, event) },
    { content: "Isolate single LoRA + single zone (set this cell to 1)", callback: () => isolateMatrixCell(node, group, item, layer) },
    null,
    ...rowMenuItems(node, group, layer).slice(3),
    null,
    { content: "Copy this LoRA column", callback: () => copyMatrixColumn(node, group, item) },
    { content: "Paste into this LoRA column", callback: () => pasteMatrixColumn(node, group, item) },
    { content: "Clear this LoRA column", callback: () => clearMatrixColumn(node, group, item) },
    { content: isColumnLocked(node, group, item) ? "Unlock this LoRA column" : "Lock this LoRA column", callback: () => toggleColumnLock(node, group, item) },
  );
  return rows;
}

class GroupsWidget {
  constructor(groups, functional = false, matrixMode = null) {
    this.name = "dynamic_groups";
    this.type = "custom";
    this.functional = functional;
    this.value = {
      key: this.name,
      version: matrixMode ? 4 : functional ? 3 : 2,
      functional_schema_version: functional ? (matrixMode ? 2 : 1) : undefined,
      matrix_mode: matrixMode || undefined,
      krea2_dit_segment_version: SEGMENT_VERSION,
      groups,
    };
    this.options = {};
  }
  computeSize() { return [0, 0]; }
  draw() {}
  serializeValue() {
    return {
      key: this.name,
      version: this.value.matrix_mode ? 4 : this.functional ? 3 : 2,
      ...(this.functional ? { functional_schema_version: this.value.matrix_mode ? 2 : 1 } : {}),
      ...(this.value.matrix_mode ? { matrix_mode: this.value.matrix_mode } : {}),
      krea2_dit_segment_version: SEGMENT_VERSION,
      groups: clone(this.value.groups),
    };
  }
}
class ExecutionStatusWidget {
  constructor() { this.name = "matrix_execution_status"; this.type = "custom"; this.value = ""; this.options = { serialize: false }; }
  computeSize() { return [0, 48]; }
  draw(ctx, node, width, y) {
    const current = functionalConfigHash(node);
    const executed = node.lastMatrixExecution?.config_hash || "not executed yet";
    const matched = current === executed;
    ctx.save(); ctx.textBaseline = "middle";
    ctx.fillStyle = matched ? "#75d68a" : executed === "not executed yet" ? "#d0b75b" : "#ff9a62";
    text(ctx, matched ? `Execution: in sync · ${current}` : `Execution: current ${current} / last ${executed}`, PAD + 12, y + 14);
    ctx.fillStyle = "#999"; text(ctx, "Zones are empirical tendencies; effective weight = assignment x top multiplier", PAD + 12, y + 35);
    ctx.restore();
  }
}

const TEST_AREA_SHORT_LABELS = ["Comp", "Subj", "Style", "Color", "Mat", "Detail"];

function normalizeTestTotalWeights(value) {
  const raw = Array.isArray(value) ? value : [];
  return FUNCTIONAL_AREAS.map((_, index) => {
    const number = Number(raw[index] ?? 1);
    return Number.isFinite(number) ? Math.max(0, Math.min(100, number)) : 1;
  });
}
function parseTestControllerConfig(value) {
  try {
    const parsed = typeof value === "string" ? JSON.parse(value) : clone(value);
    if (parsed && typeof parsed === "object") return parsed;
  } catch (error) {
    console.warn(`[${EXTENSION}] test controller config`, error);
  }
  return { version: 2, default_weights: [1, 1, 1, 1, 1, 1], loras: [] };
}
function testControllerConfigWidget(node) {
  return (node.widgets || []).find(widget => widget.name === "test_matrix_config");
}
function hideTestControllerConfigWidget(node) {
  const widget = testControllerConfigWidget(node);
  if (!widget || widget._yebanHidden) return widget;
  widget.computeSize = () => [0, 0];
  widget.draw = () => {};
  widget._yebanHidden = true;
  return widget;
}
function testControllerKey(group, item) {
  return `${group.id}/${item.id}`;
}
function testControllerSourceRows(node) {
  const rows = [];
  for (const group of upstreamGroups(node)) {
    for (const item of group.loras || []) {
      if (!item?.lora) continue;
      rows.push({ group, item, key: testControllerKey(group, item) });
    }
  }
  return rows;
}
function writeTestControllerConfig(node) {
  const widget = hideTestControllerConfigWidget(node);
  if (!widget) return;
  const activeRows = (node.testControllerRows || []).map(row => ({
    group_id: row.group.id,
    lora_id: row.item.id,
    lora: row.item.lora,
    uniform_enabled: row.uniformEnabled === true,
    uniform_total_weight: Math.max(0, Math.min(100, Number(row.uniformTotalWeight) || 0)),
    total_weights: normalizeTestTotalWeights(row.totalWeights),
  }));
  const activeIds = new Set(activeRows.map(row => `${row.group_id}/${row.lora_id}`));
  const activeNames = new Set(activeRows.map(row => row.lora));
  const inactiveRows = (node.testControllerStoredRows || []).filter(row =>
    !activeIds.has(`${row.group_id}/${row.lora_id}`) && !activeNames.has(row.lora)
  );
  const config = {
    version: 2,
    default_weights: normalizeTestTotalWeights(node.testControllerDefaultWeights),
    loras: [...activeRows, ...inactiveRows],
  };
  node.testControllerStoredRows = clone(config.loras);
  widget.value = JSON.stringify(config);
  node.properties ||= {};
  node.properties[TEST_CONTROLLER_STATE_PROPERTY] = clone(config);
}
class TestControllerHeaderWidget {
  constructor() { this.name = "test_controller_header"; this.type = "custom"; this.value = ""; this.options = { serialize: false }; }
  computeSize() { return [0, 48]; }
  draw(ctx, node, width, y) {
    ctx.save(); ctx.textBaseline = "middle";
    ctx.fillStyle = "#75d68a"; ctx.font = `bold ${LiteGraph.NODE_TEXT_SIZE}px Arial`;
    text(ctx, `Controller test weights · read ${(node.testControllerRows || []).length} LoRA(s)`, PAD, y + 14);
    ctx.font = `${LiteGraph.NODE_TEXT_SIZE}px Arial`; ctx.fillStyle = "#aaa";
    text(ctx, "Values below are Final Total Weights, unaffected by loader zone toggles or top multipliers", PAD, y + 35);
    ctx.restore();
  }
}
class TestControllerLoraWidget {
  constructor(row) {
    this.name = `test_lora_${row.group.id}_${row.item.id}`;
    this.type = "custom";
    this.row = row;
    this.value = "";
    this.options = { serialize: false };
    this.boxes = [];
    this.uniformToggleBox = null;
    this.uniformWeightBox = null;
  }
  computeSize() { return [0, 60]; }
  draw(ctx, node, width, y) {
    const cellWidth = (width - PAD * 2 - 5 * 5) / 6;
    const file = String(this.row.item.lora || "LoRA").replaceAll("\\", "/").split("/").pop().replace(/\.safetensors$/i, "");
    ctx.save(); ctx.textBaseline = "middle"; ctx.fillStyle = LiteGraph.WIDGET_TEXT_COLOR;
    ctx.font = `bold ${LiteGraph.NODE_TEXT_SIZE}px Arial`;
    text(ctx, `L${this.row.index} · ${file}`, PAD, y + 12);
    this.uniformToggleBox = [width - PAD - 230, y + 1, 90, 22];
    this.uniformWeightBox = [width - PAD - 134, y + 1, 134, 22];
    ctx.fillStyle = this.row.uniformEnabled ? "#315f43" : LiteGraph.WIDGET_BGCOLOR;
    ctx.strokeStyle = this.row.uniformEnabled ? "#75d68a" : LiteGraph.WIDGET_OUTLINE_COLOR;
    rect(ctx, ...this.uniformToggleBox);
    ctx.fillStyle = this.row.uniformEnabled ? "#a8e8b7" : LiteGraph.WIDGET_TEXT_COLOR;
    text(ctx, `Uniform ${this.row.uniformEnabled ? "on" : "off"}`, this.uniformToggleBox[0] + 8, y + 12);
    ctx.fillStyle = LiteGraph.WIDGET_BGCOLOR; ctx.strokeStyle = LiteGraph.WIDGET_OUTLINE_COLOR;
    rect(ctx, ...this.uniformWeightBox);
    ctx.fillStyle = LiteGraph.WIDGET_TEXT_COLOR;
    text(ctx, "Total weight", this.uniformWeightBox[0] + 8, y + 12);
    text(ctx, Number(this.row.uniformTotalWeight).toFixed(2), width - PAD - 8, y + 12, "right");
    ctx.font = `${Math.max(10, LiteGraph.NODE_TEXT_SIZE - 2)}px Arial`;
    this.boxes = [];
    for (let index = 0; index < 6; index += 1) {
      const x = PAD + index * (cellWidth + 5);
      const box = [x, y + 27, cellWidth, 25];
      this.boxes.push(box);
      ctx.fillStyle = this.row.uniformEnabled ? "#222" : LiteGraph.WIDGET_BGCOLOR;
      ctx.strokeStyle = this.row.uniformEnabled ? "#444" : LiteGraph.WIDGET_OUTLINE_COLOR;
      rect(ctx, ...box);
      ctx.fillStyle = this.row.uniformEnabled ? "#666" : LiteGraph.WIDGET_TEXT_COLOR;
      text(ctx, TEST_AREA_SHORT_LABELS[index], x + 7, y + 39);
      text(ctx, Number(this.row.totalWeights[index]).toFixed(2), x + cellWidth - 7, y + 39, "right");
    }
    ctx.restore();
  }
  mouse(event, pos, node) {
    if (event.type !== "pointerdown") return false;
    if (inside(pos, this.uniformToggleBox)) {
      this.row.uniformEnabled = !this.row.uniformEnabled;
      writeTestControllerConfig(node);
      node.setDirtyCanvas?.(true, true);
      return true;
    }
    if (inside(pos, this.uniformWeightBox)) {
      app.canvas.prompt(
        "Uniform final total weight",
        this.row.uniformTotalWeight,
        value => {
          const number = Number(value);
          if (!Number.isFinite(number)) return;
          this.row.uniformTotalWeight = Math.max(0, Math.min(100, number));
          writeTestControllerConfig(node);
          node.setDirtyCanvas?.(true, true);
        },
        event,
      );
      return true;
    }
    const index = this.boxes.findIndex(box => inside(pos, box));
    if (index < 0) return false;
    if (this.row.uniformEnabled) return true;
    app.canvas.prompt(
      `${FUNCTIONAL_AREAS[index].name} · Final Total Weight`,
      this.row.totalWeights[index],
      value => {
        const number = Number(value);
        if (!Number.isFinite(number)) return;
        this.row.totalWeights[index] = Math.max(0, Math.min(100, number));
        writeTestControllerConfig(node);
        node.setDirtyCanvas?.(true, true);
      },
      event,
    );
    return true;
  }
}
class EnergyAnalysisWidget {
  constructor() { this.name = "matrix_energy_analysis"; this.type = "custom"; this.value = ""; this.options = { serialize: false }; this.box = {}; }
  computeSize() { return [0, 34]; }
  draw(ctx, node, width, y) {
    const buttonW = 76;
    this.box.button = [width - PAD - buttonW, y + 4, buttonW, 25];
    ctx.save(); ctx.textBaseline = "middle";
    ctx.fillStyle = node.energyAnalysisRunning ? "#d0b75b" : LiteGraph.WIDGET_TEXT_COLOR;
    text(ctx, node.energyAnalysisStatus || energyStatusFromProperties(node), PAD + 12, y + 17);
    ctx.fillStyle = node.energyAnalysisRunning ? "#4a432b" : "#303b49";
    ctx.strokeStyle = node.energyAnalysisRunning ? "#d0b75b" : "#7fa7ff";
    rect(ctx, ...this.box.button, 4);
    ctx.fillStyle = node.energyAnalysisRunning ? "#e5d48e" : "#b8ceff";
    text(ctx, node.energyAnalysisRunning ? "Analyzing" : "Analyze", this.box.button[0] + buttonW / 2, y + 17, "center");
    ctx.restore();
  }
  mouse(event, pos, node) {
    if (event.type !== "pointerdown" || !inside(pos, this.box.button) || node.energyAnalysisRunning) return false;
    void analyzeMatrixEnergy(node);
    return true;
  }
}
class RouteWidget {
  constructor(value, label, property = "dynamicRoute", statusProperty = "_routeStatus", name = "dynamic_route") {
    this.name = name; this.type = "custom"; this.value = { key: name, route: Math.max(0, Math.min(16, Number(value?.route ?? value ?? 0) || 0)) };
    this.options = {}; this.label = label; this.property = property; this.statusProperty = statusProperty; this.box = {};
  }
  computeSize() { return [0, 28]; }
  serializeValue() { return { key: this.name, route: this.value.route }; }
  draw(ctx, node, width, y) {
    this.box.row = [PAD, y + 3, width - PAD * 2, 22];
    const status = node[this.statusProperty] || (this.value.route ? `Route ${this.value.route} · waiting` : "Off");
    ctx.save(); ctx.textBaseline = "middle"; ctx.fillStyle = LiteGraph.WIDGET_BGCOLOR; ctx.strokeStyle = LiteGraph.WIDGET_OUTLINE_COLOR; rect(ctx, ...this.box.row);
    ctx.fillStyle = LiteGraph.WIDGET_TEXT_COLOR; text(ctx, this.label, PAD + 12, y + 14); text(ctx, status, width - PAD - 10, y + 14, "right"); ctx.restore();
  }
  mouse(event, pos, node) {
    if (event.type !== "pointerdown" || !inside(pos, this.box.row)) return false;
    const current = this.value.route;
    const items = [{ content: current ? "Off" : "✓ Off", callback: () => this.apply(node, 0) }];
    for (let index = 1; index <= 16; index += 1) items.push({ content: current === index ? `✓ Route ${index}` : `Route ${index}`, callback: () => this.apply(node, index) });
    new LiteGraph.ContextMenu(items, { event, title: this.label });
    return true;
  }
  apply(node, route) {
    this.value.route = route; node[this.property] = route; node[this.statusProperty] = route ? `Route ${route} · waiting` : "Off";
    const match = String(this.property || "").match(/^dynamicRoute(\d+)$/);
    if (match) {
      const index = Number(match[1]) - 1;
      node.dynamicRoutes ||= Array(8).fill(0);
      node.dynamicRoutes[index] = route;
      if (index === 0) node.dynamicRoute = route;
    }
    globalThis.__yebanScheduleKrea2LoraRouteSync?.(); node.setDirtyCanvas?.(true, true);
  }
}
class MatrixWidget {
  constructor(group, functional = false, matrixV2 = false) {
    this.group = group;
    this.functional = functional;
    this.matrixV2 = matrixV2;
    this.layers = layersFor(functional);
    this.name = `matrix_${group.id}`;
    this.type = "custom";
    this.value = "";
    this.options = { serialize: false };
    this.box = {};
  }
  computeSize() {
    const header = 36 + Math.max(1, this.group.loras.length) * 34 + 12;
    const wrapRows = this.matrixV2
      ? Math.max(1, Math.ceil(this.group.loras.length / MATRIX_COLUMNS_PER_ROW))
      : 1;
    const layerHeight = (this.functional ? 43 : 35) + (wrapRows - 1) * MATRIX_CELL_ROW_STEP;
    return [0, header + this.layers.length * layerHeight + 38];
  }
  draw(ctx, node, width, y) {
    const group = this.group, loras = group.loras || [], btnH = 24;
    const wrapColumns = this.matrixV2 ? MATRIX_COLUMNS_PER_ROW : Math.max(1, loras.length);
    const columnCount = Math.min(wrapColumns, Math.max(1, loras.length));
    const wrapRows = this.matrixV2 ? Math.max(1, Math.ceil(loras.length / wrapColumns)) : 1;
    const gap = this.matrixV2 ? 6 : loras.length > 5 ? 4 : 6;
    const layerHeight = (this.functional ? 43 : 35) + (wrapRows - 1) * MATRIX_CELL_ROW_STEP;
    // Debounced + cached, so calling this per repaint is cheap.
    requestCoverage(loras.map(item => item.lora));
    const totalW = 86, minLabelW = this.functional ? 220 : 190, available = width - PAD * 2 - totalW - minLabelW;
    const hasEnergy = node.functionalMatrixV2 && loras.some(item => storedEnergy(node, item.lora)?.ok);
    const btnW = Math.max(44, Math.min(hasEnergy ? 112 : 64, Math.floor((available - Math.max(0, columnCount - 1) * gap) / columnCount)));
    const labelW = Math.max(minLabelW, width - PAD * 2 - totalW - columnCount * btnW - Math.max(0, columnCount - 1) * gap);
    this.box = { title: [PAD, y + 2, width - PAD * 2, 28], loras: [], labels: [], cells: [], add: [PAD, y + this.computeSize()[1] - 32, width - PAD * 2, 24] };
    const activity = groupActivity(group, this.functional);
    const photography = /摄影|photography/i.test(group.title) || /photography/i.test(group.id);
    const groupStatus = `${photography ? "Photography" : "Group"}: ${activity.enabled ? "enabled" : "off"} ${activity.active}/${activity.total}`;
    ctx.save(); ctx.textBaseline = "middle"; ctx.fillStyle = LiteGraph.WIDGET_TEXT_COLOR; ctx.font = `bold ${LiteGraph.NODE_TEXT_SIZE + 2}px Arial`; text(ctx, group.title, PAD + 8, y + 18);
    ctx.font = `${LiteGraph.NODE_TEXT_SIZE}px Arial`; ctx.fillStyle = activity.enabled ? "#75d68a" : "#888"; text(ctx, groupStatus, width - PAD - 8, y + 18, "right");
    ctx.font = `${LiteGraph.NODE_TEXT_SIZE}px Arial`;
    let rowY = y + 38;
    for (const [index, item] of loras.entries()) {
      const color = colorFor(item);
      const modeW = this.functional ? 0 : 150, strengthW = 88, quickW = node.functionalMatrixV2 ? 62 : 0, right = width - PAD;
      const modeX = right - modeW;
      const strengthX = modeX - strengthW;
      const quickX = strengthX - quickW;
      this.box.loras[index] = {
        row: [PAD, rowY + 2, width - PAD * 2, 28],
        toggle: [PAD + 4, rowY + 5, 22, 22],
        name: [PAD, rowY + 2, quickX - PAD, 28],
        solo: node.functionalMatrixV2 ? [quickX + 2, rowY + 5, 26, 22] : null,
        mute: node.functionalMatrixV2 ? [quickX + 32, rowY + 5, 26, 22] : null,
        strength: [strengthX, rowY + 2, strengthW, 28],
        txtfusion: this.functional ? null : [modeX + 3, rowY + 5, modeW - 6, 22],
      };
      ctx.fillStyle = item.on ? `${color}30` : LiteGraph.WIDGET_BGCOLOR; ctx.strokeStyle = item.on ? color : "#666"; rect(ctx, PAD, rowY + 2, width - PAD * 2, 28, 5);
      ctx.fillStyle = item.on ? color : "#777"; ctx.beginPath(); ctx.arc(PAD + 16, rowY + 16, 9, 0, Math.PI * 2); ctx.fill();
      const columnLocked = node.functionalMatrixV2 && isColumnLocked(node, group, item);
      ctx.fillStyle = LiteGraph.WIDGET_TEXT_COLOR; text(ctx, `${labelFor(item.visual_index)}｜${fit(ctx, item.lora, quickX - PAD - 42)}${columnLocked ? " [L]" : ""}`, PAD + 34, rowY + 16);
      if (node.functionalMatrixV2) {
        const solo = isSoloTarget(node, group, item), muted = item.on === false;
        ctx.fillStyle = solo ? "#426d4b" : "#303030"; ctx.strokeStyle = solo ? "#75d68a" : "#666"; rect(ctx, ...this.box.loras[index].solo, 4);
        ctx.fillStyle = solo ? "#9af0a9" : "#aaa"; text(ctx, "S", this.box.loras[index].solo[0] + 13, rowY + 16, "center");
        ctx.fillStyle = muted ? "#6b3d3d" : "#303030"; ctx.strokeStyle = muted ? "#ff8a8a" : "#666"; rect(ctx, ...this.box.loras[index].mute, 4);
        ctx.fillStyle = muted ? "#ffaaaa" : "#aaa"; text(ctx, "M", this.box.loras[index].mute[0] + 13, rowY + 16, "center");
      }
      text(ctx, `x${item.strength.toFixed(2)}`, modeX - 8, rowY + 16, "right");
      if (!this.functional) {
        ctx.fillStyle = item.on ? "#263241" : "#303030"; ctx.strokeStyle = item.on ? color : "#666"; rect(ctx, ...this.box.loras[index].txtfusion, 4);
        // Show the multiplier the txtfusion patches really get.  It used to be
        // an invisible derived value, which made sparse layer setups misleading.
        const fusion = txtfusionMultiplier(item);
        const fusionText = `${TXTFUSION_LABELS[item.txtfusion_mode]} ${fusion.toFixed(2)} ▼`;
        ctx.fillStyle = item.on ? color : "#999"; text(ctx, fusionText, modeX + modeW / 2, rowY + 16, "center");
      }
      rowY += 34;
    }
    rowY += 10;
    for (let layer = 0; layer < this.layers.length; layer += 1) {
      // Dim the row label when every LoRA in this group is dead here.
      const withLora = loras.filter(item => item.lora);
      const allDead = withLora.length > 0 && withLora.every(item => segmentDead(item.lora, layer, this.functional));
      const rowLocked = node.functionalMatrixV2 && isRowLocked(node, group, layer);
      this.box.labels[layer] = [PAD, rowY + 2, labelW - 8, layerHeight - 8];
      ctx.fillStyle = rowLocked ? "#d4b24c" : allDead ? DEAD_TEXT : LiteGraph.WIDGET_TEXT_COLOR;
      ctx.font = `bold ${LiteGraph.NODE_TEXT_SIZE + (this.functional ? 2 : 1)}px Arial`;
      const boundary = this.functional ? ` · ${FUNCTIONAL_AREAS[layer].blocks}` : "";
      const rowTitle = allDead ? `${this.layers[layer]} (no weights)` : `${this.layers[layer]}${boundary}`;
      const contentHeight = btnH + (wrapRows - 1) * MATRIX_CELL_ROW_STEP;
      const rowCenterY = rowY + 5 + contentHeight / 2;
      text(ctx, `${rowTitle}${rowLocked ? " [L]" : ""}`, PAD + 18, rowCenterY);
      ctx.font = `${LiteGraph.NODE_TEXT_SIZE}px Arial`;
      this.box.cells[layer] = [];
      let total = 0;
      for (const [index, item] of loras.entries()) {
        const wrapRow = Math.floor(index / wrapColumns);
        const wrapColumn = index % wrapColumns;
        const cellX = PAD + labelW + wrapColumn * (btnW + gap);
        const cellY = rowY + 5 + wrapRow * MATRIX_CELL_ROW_STEP;
        const value = Number(weightsFor(item, this.functional)?.[layer] || 0);
        const dead = segmentDead(item.lora, layer, this.functional);
        const locked = node.functionalMatrixV2 && isCellLocked(node, group, item, layer);
        // A dead cell contributes nothing no matter what number it holds, so
        // it must not inflate the total either.
        total += item.on !== false && item.lora && !dead ? value * Number(item.strength || 0) : 0;
        this.box.cells[layer][index] = [cellX, cellY, btnW, btnH];
        const active = item.on !== false && item.lora && value !== 0 && !dead;
        const color = colorFor(item);
        ctx.fillStyle = dead ? DEAD_FILL : locked ? "#3b3627" : active ? "#2f3a48" : "#303030";
        ctx.strokeStyle = dead ? DEAD_STROKE : locked ? "#d4b24c" : active ? color : "#666";
        rect(ctx, cellX, cellY, btnW, btnH, 4);
        // Hatch dead cells so "I set this to 0" stays visually distinct from
        // "this LoRA has no weights here at all".
        if (dead) hatch(ctx, cellX, cellY, btnW, btnH);
        const label = labelFor(item.visual_index);
        const energy = node.functionalMatrixV2 ? functionalEnergyPercent(node, item, layer) : null;
        let short;
        if (energy != null) {
          const lockMark = locked ? "L" : "";
          short = btnW >= 94
            ? `${label} ${value.toFixed(2)}${lockMark} | ${energy.toFixed(1)}%`
            : btnW >= 70
              ? `${label} ${value.toFixed(1)}${lockMark}|${Math.round(energy)}%`
              : `${label}${lockMark}|${Math.round(energy)}%`;
        } else {
          short = dead
            ? (btnW < 50 ? "" : label)
            : locked ? (btnW < 50 ? `${label}L` : `${label} ${value.toFixed(btnW < 58 ? 1 : 2)}L`)
            : btnW < 50 ? label : btnW < 58 ? `${label} ${value.toFixed(1)}` : `${label} ${value.toFixed(2)}`;
        }
        ctx.fillStyle = dead ? DEAD_TEXT : locked ? "#e2c76d" : active ? color : "#999";
        if (short) text(ctx, short, cellX + btnW / 2, cellY + btnH / 2, "center");
      }
      // Warn when one segment accumulates too much weight across LoRAs.
      ctx.fillStyle = total >= TOTAL_DANGER ? "#ff6b6b" : total >= TOTAL_WARN ? "#e8c547" : LiteGraph.WIDGET_TEXT_COLOR;
      text(ctx, `T ${total.toFixed(2)}`, width - PAD - 16, rowCenterY, "right");
      rowY += layerHeight;
    }
    ctx.fillStyle = LiteGraph.WIDGET_BGCOLOR; ctx.strokeStyle = LiteGraph.WIDGET_OUTLINE_COLOR; rect(ctx, ...this.box.add);
    ctx.fillStyle = LiteGraph.WIDGET_TEXT_COLOR; text(ctx, "+ Add LoRA", width / 2, this.box.add[1] + 12, "center");
    ctx.restore();
  }
  hitMenu(pos) {
    if (inside(pos, this.box.title)) return { kind: "group", widget: this, group: this.group };
    for (const [index, boxes] of (this.box.loras || []).entries()) {
      if (inside(pos, boxes.row)) return { kind: "lora", widget: this, group: this.group, item: this.group.loras[index] };
    }
    for (const [layer, box] of (this.box.labels || []).entries()) if (inside(pos, box)) return { kind: "row", widget: this, group: this.group, layer };
    for (const [layer, row] of (this.box.cells || []).entries()) for (const [index, box] of row.entries()) if (inside(pos, box)) return { kind: "cell", widget: this, group: this.group, item: this.group.loras[index], layer };
    return null;
  }
  mouse(event, pos, node) {
    if (event.type !== "pointerdown") return false;
    if (inside(pos, this.box.title)) {
      if (event.button === 2) new LiteGraph.ContextMenu(groupMenuItems(node, this.group), { event, title: this.group.title, className: "dark" });
      else renameGroup(node, this.group, event);
      return true;
    }
    for (const [index, boxes] of (this.box.loras || []).entries()) {
      const item = this.group.loras[index];
      if (event.button === 2 && inside(pos, boxes.row)) { new LiteGraph.ContextMenu(loraMenuItems(node, this.group, item), { event, title: labelFor(item.visual_index), className: "dark" }); return true; }
      if (inside(pos, boxes.solo)) { toggleMatrixSolo(node, this.group, item); return true; }
      if (inside(pos, boxes.mute)) { toggleMatrixMute(node, item); return true; }
      if (inside(pos, boxes.toggle)) { node.functionalMatrixV2 ? toggleMatrixMute(node, item) : (item.on = !item.on, node.setDirtyCanvas?.(true, true)); return true; }
      if (inside(pos, boxes.txtfusion)) { new LiteGraph.ContextMenu(txtfusionMenuItems(node, item), { event, title: "TextFusion mode", className: "dark" }); return true; }
      if (inside(pos, boxes.name)) { chooseLora(event, value => { item.lora = value; requestCoverage(value); node.setDirtyCanvas?.(true, true); }); return true; }
      if (inside(pos, boxes.strength)) { app.canvas.prompt("LoRA top multiplier", item.strength, value => { const n = Number(value); if (Number.isFinite(n)) { item.strength = Math.max(0, n); node.setDirtyCanvas?.(true, true); } }, event); return true; }
    }
    for (const [layer, box] of (this.box.labels || []).entries()) if (inside(pos, box) && node.functionalMatrixV2) {
      new LiteGraph.ContextMenu(rowMenuItems(node, this.group, layer), { event, title: FUNCTIONAL_LAYERS[layer], className: "dark" });
      return true;
    }
    for (const [layer, row] of (this.box.cells || []).entries()) {
      for (const [index, box] of row.entries()) if (inside(pos, box)) {
        const item = this.group.loras[index];
        if (node.functionalMatrixV2) {
          if (event.button === 2 || isCellLocked(node, this.group, item, layer)) new LiteGraph.ContextMenu(cellMenuItems(node, this.group, item, layer, event), { event, title: `${FUNCTIONAL_LAYERS[layer]} · ${labelFor(item.visual_index)}`, className: "dark" });
          else promptCellValue(node, this.group, item, layer, event);
          return true;
        }
        // Explain instead of silently accepting a value that cannot do anything.
        if (segmentDead(item.lora, layer, this.functional)) {
          const info = coverageOf(item.lora);
          const blocks = Array.isArray(info?.blocks) ? info.blocks.join(", ") : "unknown";
          new LiteGraph.ContextMenu([
            { content: `This LoRA has no weights in "${this.layers[layer]}"`, disabled: true },
            { content: `It only trained blocks: ${blocks}`, disabled: true },
            null,
            { content: "Set a value anyway", callback: () => promptCellValue(node, this.group, item, layer, event) },
          ], { event, title: `${labelFor(item.visual_index)} · invalid segment`, className: "dark" });
          return true;
        }
        promptCellValue(node, this.group, item, layer, event);
        return true;
      }
    }
    if (inside(pos, this.box.add)) {
      chooseLora(event, value => {
        const initialWeights = this.functional && node.functionalMatrixV2
          ? { functional_weights: Array(FUNCTIONAL_LAYERS.length).fill(0) }
          : {};
        this.group.loras.push(
          normalizeLora(
            { id: `lora_${Date.now()}`, visual_index: nextVisualIndex(this.group), lora: value, ...initialWeights },
            this.group.loras.length,
            this.functional,
          ),
        );
        rebuildLoader(node);
      });
      return true;
    }
    return false;
  }
}

function matrixToolsMenuItems(node, event) {
  const state = editorState(node), store = presetStore(node);
  const lockCount = Object.keys(state.locked_rows).length + Object.keys(state.locked_columns).length;
  const items = [
    { content: state.undo ? `Undo: ${state.undo.label}` : "No matrix operation to undo", disabled: !state.undo, callback: () => restoreMatrixUndo(node) },
    { content: state.solo ? "Exit current Solo" : "No active Solo", disabled: !state.solo, callback: () => exitMatrixSolo(node) },
    { content: lockCount ? `Unlock all (${lockCount})` : "Nothing locked", disabled: !lockCount, callback: () => unlockAllMatrix(node) },
    null,
    { content: "Clear all unlocked cells", callback: () => clearUnlockedMatrix(node) },
    { content: "Save current matrix as preset...", callback: () => saveMatrixPreset(node, event) },
  ];
  if (store.items.length) {
    items.push(null, { content: `Presets stored in workflow (${store.items.length})`, disabled: true });
    for (const preset of store.items) items.push(
      { content: `Load preset: ${preset.name}`, callback: () => loadMatrixPreset(node, preset) },
      { content: `Delete preset: ${preset.name}`, callback: () => deleteMatrixPreset(node, preset) },
    );
  }
  items.push(null, { content: "Physical boundaries of the six zones", disabled: true });
  for (let layer = 0; layer < FUNCTIONAL_LAYERS.length; layer += 1) items.push({ content: areaInfoLine(layer), disabled: true });
  items.push({ content: "Zone names come from empirical testing; the physical boundaries are the actual routing ranges", disabled: true });
  return items;
}
class MatrixToolsWidget {
  constructor() { this.name = "matrix_tools"; this.type = "custom"; this.value = ""; this.options = { serialize: false }; this.box = {}; }
  computeSize() { return [0, 34]; }
  draw(ctx, node, width, y) {
    const state = editorState(node), store = presetStore(node);
    const lockCount = Object.keys(state.locked_rows).length + Object.keys(state.locked_columns).length;
    const photographyGroups = (node.matrixGroups || []).filter(group => /摄影|photography/i.test(group.title) || /photography/i.test(group.id));
    const photography = photographyGroups.reduce((summary, group) => {
      const activity = groupActivity(group, true);
      summary.active += activity.active; summary.total += activity.total; return summary;
    }, { active: 0, total: 0 });
    const photoText = photographyGroups.length ? `photography ${photography.active ? "on" : "off"} ${photography.active}/${photography.total}` : "no photography group";
    const detail = `${state.solo ? "Solo" : "free matrix"} · locks ${lockCount} · presets ${store.items.length} · ${photoText}`;
    this.box.row = [PAD, y + 3, width - PAD * 2, 27];
    ctx.save(); ctx.textBaseline = "middle"; ctx.fillStyle = LiteGraph.WIDGET_BGCOLOR; ctx.strokeStyle = LiteGraph.WIDGET_OUTLINE_COLOR; rect(ctx, ...this.box.row);
    ctx.fillStyle = LiteGraph.WIDGET_TEXT_COLOR; ctx.font = `bold ${LiteGraph.NODE_TEXT_SIZE}px Arial`; text(ctx, "Matrix Tools ▼", PAD + 12, y + 17);
    ctx.font = `${LiteGraph.NODE_TEXT_SIZE}px Arial`; ctx.fillStyle = photography.active ? "#75d68a" : "#999"; text(ctx, detail, width - PAD - 12, y + 17, "right"); ctx.restore();
  }
  mouse(event, pos, node) {
    if (event.type !== "pointerdown" || !inside(pos, this.box.row)) return false;
    new LiteGraph.ContextMenu(matrixToolsMenuItems(node, event), { event, title: "Matrix Tools", className: "dark" });
    return true;
  }
}
function findMatrixMenuTarget(node, canvasX, canvasY) {
  const local = [canvasX - node.pos[0], canvasY - node.pos[1]];
  for (const widget of node.widgets || []) {
    if (widget instanceof MatrixWidget) {
      const hit = widget.hitMenu(local);
      if (hit) return hit;
    }
  }
  return null;
}
function showMatrixMenu(event, node, target) {
  if (!target) return false;
  event?.preventDefault?.();
  event?.stopPropagation?.();
  if (target.kind === "group") {
    new LiteGraph.ContextMenu(groupMenuItems(node, target.group), { event, title: target.group.title, className: "dark" });
    return true;
  }
  if (target.kind === "lora") {
    new LiteGraph.ContextMenu(loraMenuItems(node, target.group, target.item), { event, title: labelFor(target.item.visual_index), className: "dark" });
    return true;
  }
  if (target.kind === "row") {
    new LiteGraph.ContextMenu(rowMenuItems(node, target.group, target.layer), { event, title: FUNCTIONAL_LAYERS[target.layer], className: "dark" });
    return true;
  }
  if (target.kind === "cell") {
    new LiteGraph.ContextMenu(cellMenuItems(node, target.group, target.item, target.layer, event), { event, title: `${FUNCTIONAL_LAYERS[target.layer]} · ${labelFor(target.item.visual_index)}`, className: "dark" });
    return true;
  }
  return false;
}
class AddGroupWidget {
  constructor() { this.name = "matrix_add_group"; this.type = "custom"; this.value = ""; this.options = { serialize: false }; this.box = {}; }
  computeSize() { return [0, 30]; }
  draw(ctx, node, width, y) { this.box.row = [PAD, y + 3, width - PAD * 2, 24]; ctx.save(); ctx.fillStyle = LiteGraph.WIDGET_BGCOLOR; ctx.strokeStyle = LiteGraph.WIDGET_OUTLINE_COLOR; rect(ctx, ...this.box.row); ctx.fillStyle = LiteGraph.WIDGET_TEXT_COLOR; ctx.textBaseline = "middle"; text(ctx, "+ Custom Group", width / 2, y + 15, "center"); ctx.restore(); }
  mouse(event, pos, node) { if (event.type !== "pointerdown" || !inside(pos, this.box.row)) return false; const index = node.matrixGroups.length + 1; node.matrixGroups.push({ id: `custom_${Date.now()}`, title: `Custom Group ${index}`, loras: [] }); rebuildLoader(node); return true; }
}
class PostGroupWidget {
  constructor(group, value = {}) {
    const scale = Number(value.scale ?? 1);
    this.group = group; this.name = `dynamic_post_${group.id}`; this.type = "custom";
    this.value = { key: this.name, group_id: group.id, group_title: group.title, enabled: value.enabled !== false, scale: Number.isFinite(scale) ? Math.max(0, scale) : 1 };
    this.options = {}; this.box = {};
  }
  computeSize() { return [0, 32]; }
  serializeValue() { return { ...this.value, key: this.name }; }
  draw(ctx, node, width, y) {
    this.box.toggle = [PAD, y + 5, 28, 22]; this.box.scale = [PAD + 36, y + 3, width - PAD * 2 - 36, 26];
    ctx.save(); ctx.textBaseline = "middle"; ctx.fillStyle = this.value.enabled ? LiteGraph.WIDGET_BGCOLOR : "#262626"; ctx.strokeStyle = LiteGraph.WIDGET_OUTLINE_COLOR; rect(ctx, PAD, y + 3, width - PAD * 2, 26);
    ctx.fillStyle = this.value.enabled ? "#68d985" : "#777"; ctx.beginPath(); ctx.arc(PAD + 15, y + 16, 6, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = LiteGraph.WIDGET_TEXT_COLOR; text(ctx, this.group.title, PAD + 36, y + 16); text(ctx, `group scale ${this.value.scale.toFixed(3)}`, width - PAD - 10, y + 16, "right"); ctx.restore();
  }
  mouse(event, pos, node) {
    if (event.type !== "pointerdown") return false;
    if (inside(pos, this.box.toggle)) { this.value.enabled = !this.value.enabled; syncPostValues(node); node.setDirtyCanvas?.(true, true); return true; }
    if (inside(pos, this.box.scale)) { app.canvas.prompt(`${this.group.title} total weight multiplier`, this.value.scale, value => { const n = Number(value); if (Number.isFinite(n)) { this.value.scale = Math.max(0, n); syncPostValues(node); node.setDirtyCanvas?.(true, true); } }, event); return true; }
    return false;
  }
}

function normalizeFunctionalScales(value) {
  return FUNCTIONAL_LAYERS.map((_, index) => Math.max(0, Math.min(10, Number(value?.[index] ?? 1) || 0)));
}
function postAreaWeight(item, areaIndex) {
  if (Array.isArray(item?.functional_weights)) return Number(item.functional_weights[areaIndex] || 0);
  const segments = FUNCTIONAL_AREAS[areaIndex]?.segments || [];
  if (!segments.length) return 0;
  const weights = normalizeWeights(item?.layer_weights);
  return segments.reduce((sum, index) => sum + Number(weights[index] || 0), 0) / segments.length;
}
function postAreaEffectiveTotal(group, areaIndex, value) {
  if (value.enabled === false) return 0;
  const areaScale = Number(value.functional_scales?.[areaIndex] || 0);
  return (group.loras || []).reduce((sum, item) => {
    if (item.on === false || !item.lora || segmentDead(item.lora, areaIndex, true)) return sum;
    return sum + Number(item.strength || 0) * postAreaWeight(item, areaIndex) * Number(value.scale || 0) * areaScale;
  }, 0);
}
class FunctionalPostGroupWidget {
  constructor(group, value = {}) {
    const scale = Number(value.scale ?? 1);
    this.group = group;
    this.name = `dynamic_post_${group.id}`;
    this.type = "custom";
    this.value = {
      key: this.name,
      group_id: group.id,
      group_title: group.title,
      enabled: value.enabled !== false,
      scale: Number.isFinite(scale) ? Math.max(0, scale) : 1,
      functional_scales: normalizeFunctionalScales(value.functional_scales),
    };
    this.options = {};
    this.box = { rows: [] };
  }
  computeSize() { return [0, 36 + FUNCTIONAL_LAYERS.length * 34]; }
  serializeValue() { return { ...this.value, functional_scales: [...this.value.functional_scales], key: this.name }; }
  draw(ctx, node, width, y) {
    requestCoverage((this.group.loras || []).map(item => item.lora));
    this.box.toggle = [PAD, y + 5, 28, 22];
    this.box.scale = [PAD + 36, y + 3, width - PAD * 2 - 36, 26];
    this.box.rows = [];
    ctx.save();
    ctx.textBaseline = "middle";
    ctx.fillStyle = this.value.enabled ? LiteGraph.WIDGET_BGCOLOR : "#262626";
    ctx.strokeStyle = LiteGraph.WIDGET_OUTLINE_COLOR;
    rect(ctx, PAD, y + 3, width - PAD * 2, 26);
    ctx.fillStyle = this.value.enabled ? "#68d985" : "#777";
    ctx.beginPath(); ctx.arc(PAD + 15, y + 16, 6, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = LiteGraph.WIDGET_TEXT_COLOR;
    ctx.font = `bold ${LiteGraph.NODE_TEXT_SIZE}px Arial`;
    text(ctx, this.group.title, PAD + 36, y + 16);
    ctx.font = `${LiteGraph.NODE_TEXT_SIZE}px Arial`;
    text(ctx, `group multiplier ${this.value.scale.toFixed(3)}`, width - PAD - 10, y + 16, "right");
    let rowY = y + 36;
    for (let index = 0; index < FUNCTIONAL_LAYERS.length; index += 1) {
      const scale = this.value.functional_scales[index];
      const total = postAreaEffectiveTotal(this.group, index, this.value);
      const box = [PAD, rowY + 3, width - PAD * 2, 27];
      this.box.rows[index] = box;
      ctx.fillStyle = this.value.enabled && scale !== 0 ? "#2f3a48" : "#303030";
      ctx.strokeStyle = scale !== 0 ? "#7fa7ff" : "#666";
      rect(ctx, ...box, 4);
      ctx.fillStyle = this.value.enabled ? LiteGraph.WIDGET_TEXT_COLOR : "#777";
      text(ctx, FUNCTIONAL_LAYERS[index], PAD + 14, rowY + 16);
      text(ctx, `x${scale.toFixed(2)} · eff ${total.toFixed(2)}`, width - PAD - 12, rowY + 16, "right");
      rowY += 34;
    }
    ctx.restore();
  }
  mouse(event, pos, node) {
    if (event.type !== "pointerdown") return false;
    if (inside(pos, this.box.toggle)) {
      this.value.enabled = !this.value.enabled;
      syncPostValues(node); node.setDirtyCanvas?.(true, true); return true;
    }
    if (inside(pos, this.box.scale)) {
      app.canvas.prompt(`${this.group.title} total weight multiplier`, this.value.scale, value => {
        const number = Number(value);
        if (Number.isFinite(number)) { this.value.scale = Math.max(0, number); syncPostValues(node); node.setDirtyCanvas?.(true, true); }
      }, event);
      return true;
    }
    for (const [index, box] of this.box.rows.entries()) {
      if (!inside(pos, box)) continue;
      app.canvas.prompt(`${this.group.title} · ${FUNCTIONAL_LAYERS[index]} post multiplier`, this.value.functional_scales[index], value => {
        const number = Number(value);
        if (Number.isFinite(number)) {
          this.value.functional_scales[index] = Math.max(0, Math.min(10, number));
          syncPostValues(node); node.setDirtyCanvas?.(true, true);
        }
      }, event);
      return true;
    }
    return false;
  }
}

function rebuildLoader(node) {
  if (node.functionalMatrixV2 === true) sanitizeEditorState(node);
  node.widgets = [];
  node.addCustomWidget(new GroupsWidget(node.matrixGroups, node.functionalMatrix === true, node.functionalMatrixV2 ? MATRIX_MODE_WEIGHTED_MIX : null));
  const route = new RouteWidget(node.dynamicRoute, "Emit Auto Route");
  node.dynamicRoute = route.value.route; node.addCustomWidget(route);
  if (node.functionalMatrixV2 === true) {
    node.addCustomWidget(new ExecutionStatusWidget());
    node.addCustomWidget(new EnergyAnalysisWidget());
    node.addCustomWidget(new MatrixToolsWidget());
  }
  for (const group of node.matrixGroups) node.addCustomWidget(new MatrixWidget(group, node.functionalMatrix === true, node.functionalMatrixV2 === true));
  node.addCustomWidget(new AddGroupWidget());
  node.setSize?.([760, Math.max(360, node.computeSize?.()[1] || 360)]);
  node.setDirtyCanvas?.(true, true);
  globalThis.__yebanScheduleKrea2LoraRouteSync?.();
}
function setupLoader(node, values = [], functional = false, functionalV2 = false) {
  node.serialize_widgets = true;
  node.functionalMatrix = functional;
  node.functionalMatrixV2 = functionalV2;
  const savedGroups = values.find(value => value?.key === "dynamic_groups");
  node.matrixMode = functionalV2 ? MATRIX_MODE_WEIGHTED_MIX : null;
  node.matrixGroups = normalizeGroups(savedGroups, functional);
  node.lastMatrixExecution = node.properties?.[EXECUTION_STATE_PROPERTY] || null;
  node.energyAnalysisStatus = energyStatusFromProperties(node);
  node.dynamicRoute = Math.max(0, Math.min(16, Number(values.find(value => value?.key === "dynamic_route")?.route ?? node.dynamicRoute ?? 0) || 0));
  rebuildLoader(node);
}
function upstreamGroups(node) {
  const merged = [];
  const used = new Set();
  const stackInputs = (node.inputs || []).filter(input => input.type === "LORA_STACK" || String(input.name || "").startsWith("lora_weight_record"));
  for (const [sourceIndex, input] of stackInputs.entries()) {
    const source = tracedMatrixSource(node, input);
    const groups = normalizeGroups(
      source?.widgets?.find(widget => widget.name === "dynamic_groups")?.value || { groups: [] },
      source?.functionalMatrix === true,
    );
    for (const group of groups) {
      if (!group.loras?.length) continue;
      const baseId = safeId(group.id, `group_${sourceIndex + 1}`);
      let id = baseId, suffix = 2;
      while (used.has(id)) { id = `${baseId}_${suffix}`; suffix += 1; }
      used.add(id);
      merged.push({ ...clone(group), id, title: group.title });
    }
  }
  return merged;
}
function stackInputs(node) {
  return (node.inputs || []).filter(input => input.type === "LORA_STACK" || String(input.name || "").startsWith("lora_weight_record"));
}
function graphLink(graph, id) {
  if (id == null || !graph) return null;
  return Array.isArray(graph.links) ? graph.links.find(link => Number(link?.id) === Number(id)) : graph.links?.[id] || null;
}
function allGraphs() {
  const out = [], seen = new Set(), walk = graph => {
    if (!graph || seen.has(graph)) return;
    seen.add(graph); out.push(graph);
    for (const node of graph._nodes || []) if (node?.subgraph) walk(node.subgraph);
  };
  walk(app.graph);
  return out;
}
function parentEntries(childGraph) {
  const entries = [];
  for (const graph of allGraphs()) for (const node of graph._nodes || []) if (node?.subgraph === childGraph) entries.push({ graph, node });
  return entries;
}
function uniqueParent(childGraph) {
  if (childGraph === app.graph) return { root: true, graph: null, node: null };
  const entries = parentEntries(childGraph);
  return entries.length === 1 ? entries[0] : null;
}
function linkedSource(node, input) {
  const link = graphLink(node.graph, input?.link);
  return link ? node.graph?.getNodeById?.(link.origin_id) : null;
}
function isMatrixLoader(node) {
  return node?.comfyClass === FUNCTIONAL_LOADER_V2
    || node?.type === FUNCTIONAL_LOADER_V2;
}
function resolveMatrixSourceFromInput(graph, input, visited = new Set()) {
  if (!graph || !input || input.link == null) return null;
  const key = `${graph.id || "root"}:${input.link}`;
  if (visited.has(key)) return null;
  visited.add(key);
  const link = graphLink(graph, input.link);
  if (!link) return null;
  if (Number(link.origin_id) === -10) {
    const parent = uniqueParent(graph);
    const parentInput = parent?.node?.inputs?.[link.origin_slot];
    return parent ? resolveMatrixSourceFromInput(parent.graph, parentInput, visited) : null;
  }
  const source = graph.getNodeById?.(link.origin_id);
  if (!source) return null;
  if (isMatrixLoader(source)) return source;
  if (source.subgraph) {
    const port = source.subgraph.outputs?.[link.origin_slot];
    for (const internalLinkId of port?.linkIds || []) {
      const resolved = resolveMatrixSourceFromInput(source.subgraph, { link: internalLinkId }, visited);
      if (resolved) return resolved;
    }
  }
  const stackInput = (source.inputs || []).find(item => item.type === "LORA_STACK" || String(item.name || "").startsWith("lora_weight_record"));
  if (stackInput?.link != null) return resolveMatrixSourceFromInput(source.graph, stackInput, visited);
  if ((source.type === "Reroute" || (source.inputs || []).length === 1) && source.inputs?.[0]?.link != null) return resolveMatrixSourceFromInput(source.graph, source.inputs[0], visited);
  return null;
}
function tracedMatrixSource(node, input) {
  return resolveMatrixSourceFromInput(node.graph, input);
}
function inferReceiveRoutesFromLinks(node) {
  const inputs = stackInputs(node);
  const routes = Array.from({ length: 8 }, (_, index) => Number(node.dynamicRoutes?.[index] || 0) || 0);
  for (let index = 0; index < Math.min(8, inputs.length); index += 1) {
    const source = tracedMatrixSource(node, inputs[index]);
    const route = Number(source?.dynamicRoute || 0) || 0;
    if (source && route > 0) {
      routes[index] = route;
      node[`_routeStatus${index + 1}`] = `Route ${route} · manual link`;
    } else if (source) {
      node[`_routeStatus${index + 1}`] = "manual link exists";
    } else if (!routes[index]) {
      node[`_routeStatus${index + 1}`] = "Off";
    }
  }
  return routes;
}
function postStateProperty(node) { return node.functionalPostV3 ? FUNCTIONAL_POST_STATE_PROPERTY : POST_SCALE_STATE_PROPERTY; }
function storeStablePostValues(node, values) {
  node.properties ||= {};
  const property = postStateProperty(node);
  const stable = { ...(node.properties[property] || {}) };
  for (const value of Object.values(values || {})) {
    if (!value?.group_id) continue;
    stable[value.group_id] = {
      group_id: value.group_id,
      group_title: value.group_title,
      enabled: value.enabled !== false,
      scale: Math.max(0, Number(value.scale ?? 1) || 0),
      ...(node.functionalPostV3 ? { functional_scales: normalizeFunctionalScales(value.functional_scales) } : {}),
    };
  }
  node.properties[property] = stable;
}
function syncPostValues(node) {
  const saved = { ...(node.postValues || {}) };
  for (const widget of node.widgets || []) {
    if (String(widget?.name || "").startsWith("dynamic_post_") && widget.value) saved[widget.name] = { ...widget.value, key: widget.name };
  }
  node.postValues = saved;
  storeStablePostValues(node, saved);
  return saved;
}
function savedPostValue(node, saved, group) {
  const stable = node.properties?.[postStateProperty(node)] || {};
  if (stable[group.id]) return stable[group.id];
  const key = `dynamic_post_${group.id}`;
  if (saved[key]) return saved[key];
  return Object.values(stable).find(value => value?.group_title === group.title)
    || Object.values(saved).find(value => value?.group_id === group.id || value?.group_title === group.title);
}
function postConnectionAffectsGroups(node, args) {
  const [type, index, , , ioSlot] = Array.from(args || []);
  if (type === LiteGraph.OUTPUT || type === "output") return false;
  const slot = ioSlot || ((type === LiteGraph.INPUT || type === "input") ? node.inputs?.[index] : null);
  if (!slot) return false;
  return slot.type === "LORA_STACK" || String(slot.name || "").startsWith("lora_weight_record");
}
function rebuildPost(node) {
  const saved = syncPostValues(node);
  const groups = upstreamGroups(node);
  node.postGroups = groups;
  node._postGroupSignature = JSON.stringify(groups.map(group => [group.id, group.title]));
  node.widgets = [];
  node.addCustomWidget(new GroupsWidget(groups));
  node.dynamicRoutes = inferReceiveRoutesFromLinks(node).map(route => Math.max(0, Math.min(16, Number(route || 0) || 0)));
  for (let index = 0; index < 8; index += 1) {
    const name = index === 0 ? "dynamic_route" : `dynamic_route_${index + 1}`;
    const property = `dynamicRoute${index + 1}`;
    const statusProperty = `_routeStatus${index + 1}`;
    const receive = new RouteWidget(node.dynamicRoutes[index], `Receive Auto Route ${index + 1}`, property, statusProperty, name);
    node[property] = receive.value.route;
    node.dynamicRoutes[index] = receive.value.route;
    node.addCustomWidget(receive);
  }
  node.dynamicRoute = node.dynamicRoutes[0] || 0;
  const emit = new RouteWidget(node.dynamicEmitRoute, "Emit Auto Route", "dynamicEmitRoute", "_emitRouteStatus", "dynamic_emit_route");
  node.dynamicEmitRoute = emit.value.route; node.addCustomWidget(emit);
  for (const group of groups) {
    const Widget = node.functionalPostV3 ? FunctionalPostGroupWidget : PostGroupWidget;
    const widget = new Widget(group, savedPostValue(node, saved, group));
    saved[`dynamic_post_${group.id}`] = widget.value;
    node.addCustomWidget(widget);
  }
  node.postValues = saved;
  syncPostValues(node);
  node.setSize?.([node.functionalPostV3 ? 540 : 360, Math.max(170, node.computeSize?.()[1] || 170)]);
  node.setDirtyCanvas?.(true, true);
}
function setupPost(node, values = [], functionalPostV3 = false) {
  node.serialize_widgets = true;
  node.functionalPostV3 = functionalPostV3;
  node.dynamicRoutes = Array.from({ length: 8 }, (_, index) => {
    const key = index === 0 ? "dynamic_route" : `dynamic_route_${index + 1}`;
    return Math.max(0, Math.min(16, Number(values.find(value => value?.key === key)?.route ?? node.dynamicRoutes?.[index] ?? 0) || 0));
  });
  node.dynamicRoute = node.dynamicRoutes[0] || 0;
  node.dynamicEmitRoute = Math.max(0, Math.min(16, Number(values.find(value => value?.key === "dynamic_emit_route")?.route ?? node.dynamicEmitRoute ?? 0) || 0));
  const serializedPostValues = Object.fromEntries(values.filter(value => String(value?.key || "").startsWith("dynamic_post_")).map(value => [value.key, value]));
  node.postValues = { ...(node.postValues || {}), ...serializedPostValues };
  storeStablePostValues(node, serializedPostValues);
  node.widgets = (node.widgets || []).filter(widget => !String(widget?.name || "").startsWith("dynamic_post_"));
  node.postGroups = normalizeGroups(values.find(value => value?.key === "dynamic_groups"));
  node.rebuildDynamicPost = () => rebuildPost(node);
  rebuildPost(node);
  globalThis.__yebanScheduleKrea2LoraRouteSync?.();
}
globalThis.__yebanKrea2MatrixPostSetup = setupPost;
globalThis.__yebanKrea2MatrixPostRebuild = rebuildPost;
globalThis.__yebanKrea2MatrixPostSync = syncPostValues;
globalThis.__yebanKrea2MatrixPostConnectionAffectsGroups = postConnectionAffectsGroups;

function testControllerSignature(node) {
  return JSON.stringify(testControllerSourceRows(node).map(row => [row.key, row.item.lora]));
}
function rebuildTestController(node) {
  const configWidget = hideTestControllerConfigWidget(node);
  const sourceWidget = (node.widgets || []).find(widget => widget.name === "area_weight_source");
  if (sourceWidget) sourceWidget.value = "controller_total_weights";
  const serialized = parseTestControllerConfig(
    configWidget?.value || node.properties?.[TEST_CONTROLLER_STATE_PROPERTY]
  );
  node.testControllerStoredRows = clone(serialized.loras || []);
  const savedRows = new Map();
  for (const row of serialized.loras || []) {
    if (!row || typeof row !== "object") continue;
    if (row.group_id && row.lora_id) savedRows.set(`${row.group_id}/${row.lora_id}`, row);
    if (row.lora) savedRows.set(`lora:${row.lora}`, row);
  }
  for (const row of node.testControllerRows || []) {
    const saved = {
      total_weights: row.totalWeights,
      uniform_enabled: row.uniformEnabled,
      uniform_total_weight: row.uniformTotalWeight,
    };
    savedRows.set(row.key, saved);
    if (row.item?.lora) savedRows.set(`lora:${row.item.lora}`, saved);
  }
  node.testControllerDefaultWeights = normalizeTestTotalWeights(serialized.default_weights);
  node.testControllerRows = testControllerSourceRows(node).map((row, index) => {
    const saved = savedRows.get(row.key) || savedRows.get(`lora:${row.item.lora}`);
    return {
      ...row,
      index: index + 1,
      uniformEnabled: saved?.uniform_enabled === true,
      uniformTotalWeight: Math.max(0, Math.min(100, Number(saved?.uniform_total_weight ?? 1) || 0)),
      totalWeights: normalizeTestTotalWeights(saved?.total_weights || node.testControllerDefaultWeights),
    };
  });
  const base = (node.widgets || []).filter(widget =>
    !(widget instanceof TestControllerHeaderWidget)
    && !(widget instanceof TestControllerLoraWidget)
  );
  node.widgets = base;
  hideTestControllerConfigWidget(node);
  node.addCustomWidget(new TestControllerHeaderWidget());
  for (const row of node.testControllerRows) node.addCustomWidget(new TestControllerLoraWidget(row));
  node._testControllerSignature = testControllerSignature(node);
  writeTestControllerConfig(node);
  node.setSize?.([760, Math.max(300, node.computeSize?.()[1] || 300)]);
  node.setDirtyCanvas?.(true, true);
}
function scheduleTestControllerRebuild(node) {
  if (node._testControllerRebuildQueued) return;
  node._testControllerRebuildQueued = true;
  requestAnimationFrame(() => {
    node._testControllerRebuildQueued = false;
    rebuildTestController(node);
  });
}
function installTestController(type, data) {
  if (data.name !== FUNCTIONAL_TEST_CONTROLLER_V1 || type.prototype._krea2MatrixTestController) return;
  type.prototype._krea2MatrixTestController = true;
  const created = type.prototype.onNodeCreated;
  const configured = type.prototype.configure;
  const connected = type.prototype.onConnectionsChange;
  const draw = type.prototype.onDrawForeground;
  const serialized = type.prototype.serialize;
  type.prototype.onNodeCreated = function () {
    created?.apply(this, arguments);
    scheduleTestControllerRebuild(this);
  };
  type.prototype.configure = function (info) {
    configured?.apply(this, arguments);
    scheduleTestControllerRebuild(this);
  };
  type.prototype.onConnectionsChange = function () {
    connected?.apply(this, arguments);
    if (postConnectionAffectsGroups(this, arguments)) scheduleTestControllerRebuild(this);
  };
  type.prototype.onDrawForeground = function (ctx) {
    draw?.apply(this, arguments);
    if (this._testControllerSignature !== testControllerSignature(this)) scheduleTestControllerRebuild(this);
  };
  type.prototype.serialize = function () {
    writeTestControllerConfig(this);
    return serialized?.apply(this, arguments);
  };
}

function installLoader(type, data) {
  if (data.name !== FUNCTIONAL_LOADER_V2 || type.prototype._krea2MatrixV2) return;
  type.prototype._krea2MatrixV2 = true;
  const functional = true;
  const functionalV2 = true;
  const created = type.prototype.onNodeCreated, configured = type.prototype.configure, refresh = type.prototype.refreshComboInNode, connected = type.prototype.onConnectionsChange, executed = type.prototype.onExecuted, getSlot = type.prototype.getSlotInPosition, getMenu = type.prototype.getSlotMenuOptions;
  type.prototype.onNodeCreated = function () { created?.apply(this, arguments); setupLoader(this, [], functional, functionalV2); void getLoras(); };
  type.prototype.configure = function (info) { configured?.call(this, { ...info, widgets_values: [] }); setupLoader(this, info?.widgets_values || [], functional, functionalV2); };
  type.prototype.onExecuted = function (message) {
    executed?.apply(this, arguments);
    if (!functionalV2) return;
    let value = message?.krea2_matrix_execution;
    if (Array.isArray(value)) value = value[0];
    try { if (typeof value === "string") value = JSON.parse(value); } catch (error) { console.error(`[${EXTENSION}] execution snapshot`, error); }
    if (value?.config_hash) {
      this.lastMatrixExecution = value;
      this.properties ||= {};
      this.properties[EXECUTION_STATE_PROPERTY] = clone(value);
      this.setDirtyCanvas?.(true, true);
    }
  };
  type.prototype.refreshComboInNode = function () { refresh?.apply(this, arguments); void getLoras(true); };
  type.prototype.onConnectionsChange = function () { connected?.apply(this, arguments); globalThis.__yebanScheduleKrea2LoraRouteSync?.(); };
  type.prototype.getSlotInPosition = function (canvasX, canvasY) {
    const slot = getSlot?.apply(this, arguments);
    if (slot) return slot;
    const target = findMatrixMenuTarget(this, canvasX, canvasY);
    return target ? { matrixMenuTarget: target, output: { type: "KREA2 MATRIX MENU" } } : slot;
  };
  type.prototype.getSlotMenuOptions = function (slot) {
    if (slot?.matrixMenuTarget) {
      showMatrixMenu(lastCanvasPointerEvent, this, slot.matrixMenuTarget);
      return undefined;
    }
    return getMenu?.apply(this, arguments);
  };
  const extraMenu = type.prototype.getExtraMenuOptions;
  type.prototype.getExtraMenuOptions = function (canvas, options) {
    extraMenu?.apply(this, arguments);
    options?.push({
      content: "LoRA memory cache...",
      callback: (value, opts, event) => void showLoraCacheMenu(event || lastCanvasPointerEvent),
    });
  };
}
function installPost(type, data) {
  if (data.name !== FUNCTIONAL_POST_V3 || type.prototype._krea2MatrixPostV2) return;
  type.prototype._krea2MatrixPostV2 = true;
  const functionalPostV3 = data.name === FUNCTIONAL_POST_V3;
  const created = type.prototype.onNodeCreated, configured = type.prototype.configure, connected = type.prototype.onConnectionsChange, draw = type.prototype.onDrawForeground;
  type.prototype.onNodeCreated = function () { created?.apply(this, arguments); setupPost(this, [], functionalPostV3); };
  type.prototype.configure = function (info) { configured?.call(this, { ...info, widgets_values: [] }); setupPost(this, info?.widgets_values || [], functionalPostV3); };
  type.prototype.onConnectionsChange = function () { connected?.apply(this, arguments); if (postConnectionAffectsGroups(this, arguments)) rebuildPost(this); else syncPostValues(this); globalThis.__yebanScheduleKrea2LoraRouteSync?.(); };
  type.prototype.onDrawForeground = function (ctx) { draw?.apply(this, arguments); };
}
app.registerExtension({
  name: EXTENSION,
  setup() { void getLoras(); },
  beforeRegisterNodeDef(type, data) {
    installLoader(type, data);
    installPost(type, data);
    installTestController(type, data);
  },
});
