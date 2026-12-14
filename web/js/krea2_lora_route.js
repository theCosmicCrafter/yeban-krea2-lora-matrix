import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// Standalone copy: generic dynamic-group nodes remain owned by the original
// node pack. Impossible names keep this extension scoped to Krea2 nodes only.
const LOADER = "__yeban_krea2_unused_loader__";
const LOADER_V2 = "__yeban_krea2_unused_loader_v2__";
const POST = "__yeban_krea2_unused_post__";
const KREA2_FUNCTIONAL_MATRIX_LOADER_V2 = "Krea2LoraFunctionalMatrixLoaderV2";
const KREA2_FUNCTIONAL_POST_V3 = "Krea2LoraFunctionalMatrixPostAdjusterV3";
const EXTENSION = "yeban.Krea2LoraRouteStandalone";
const LOADER_STATE_PROPERTY = "_yeban_dynamic_lora_state";
const LEFT = 10;
const RIGHT = 10;
const MODES = ["Total weight normalization", "RMS energy normalization"];
const POST_MODES = ["No normalization", ...MODES];
const DEFAULT_GROUPS = [
    { id: "person", title: "Character LoRA", normalized: false, target: 1, mode: "No normalization" },
    { id: "style", title: "Style LoRA", normalized: true, target: 1, mode: "Total weight normalization" },
    { id: "quality", title: "Quality LoRA", normalized: true, target: 1, mode: "Total weight normalization" },
    { id: "nsfw", title: "NSFW LoRA", normalized: true, target: 1, mode: "Total weight normalization" },
];
let loraRequest = null;
let lastLoras = [];
let lastCanvasPointerEvent = null;
let routeSyncQueued = false;
let routeSyncRunning = false;
window.addEventListener("pointerdown", (event) => { if (event.button === 2) lastCanvasPointerEvent = event; }, true);

const clone = (value) => JSON.parse(JSON.stringify(value));
const inside = (pos, box) => box && pos[0] >= box[0] && pos[0] <= box[0] + box[2] && pos[1] >= box[1] && pos[1] <= box[1] + box[3];
const round = (ctx, x, y, w, h, r = 5) => { ctx.beginPath(); ctx.roundRect ? ctx.roundRect(x, y, w, h, r) : ctx.rect(x, y, w, h); ctx.fill(); ctx.stroke(); };
const text = (ctx, value, x, y, align = "left") => { ctx.textAlign = align; ctx.fillText(String(value), x, y); };
const trim = (ctx, value, width) => { value = String(value || ""); if (ctx.measureText(value).width <= width) return value; while (value.length && ctx.measureText(`${value}...`).width > width) value = value.slice(0, -1); return `${value}...`; };
const toggle = (ctx, x, y, on) => { ctx.fillStyle = on ? "#8aa7c4" : "#555"; ctx.strokeStyle = "#777"; round(ctx, x, y, 18, 12, 6); ctx.fillStyle = on ? "#d8e8f7" : "#222"; ctx.beginPath(); ctx.arc(x + (on ? 12 : 6), y + 6, 4, 0, Math.PI * 2); ctx.fill(); };

function normalizeGroup(group, index = 0) {
    const id = String(group?.id || `group_${index + 1}`).replace(/[^a-zA-Z0-9_-]/g, "_") || `group_${index + 1}`;
    const normalized = group?.normalized !== false;
    return { id, title: String(group?.title || id), normalized, target: Number.isFinite(Number(group?.target)) ? Number(group.target) : 1, mode: normalized && MODES.includes(group?.mode) ? group.mode : (normalized ? "Total weight normalization" : "No normalization") };
}
function normalizeGroups(value) {
    const source = Array.isArray(value?.groups) ? value.groups : DEFAULT_GROUPS;
    const seen = new Set();
    const groups = source.map(normalizeGroup).filter((group) => !seen.has(group.id) && seen.add(group.id));
    return groups.length ? groups : clone(DEFAULT_GROUPS);
}
async function loras(force = false) {
    if (!force && lastLoras.length) return lastLoras;
    if (loraRequest) return loraRequest;
    loraRequest = (async () => { try { const response = await api.fetchApi(`/object_info?lora_refresh=${Date.now()}`, { cache: "no-store" }); const info = await response.json(); const names = [info?.LoraLoaderModelOnly?.input?.required?.lora_name?.[0], info?.LoraLoader?.input?.required?.lora_name?.[0]].find(Array.isArray)?.filter(Boolean) || []; if (names.length) lastLoras = names; return lastLoras; } catch (error) { console.error(`[${EXTENSION}] LoRA refresh failed`, error); return lastLoras; } })();
    const request = loraRequest; try { return await request; } finally { if (loraRequest === request) loraRequest = null; }
}
function chooseLora(event, items, callback) { if (!items.length) return alert("No LoRA list received. Press R first to refresh the model list."); new LiteGraph.ContextMenu(items, { event, title: "Select LoRA", className: "dark", scale: Math.max(1, app.canvas?.ds?.scale ?? 1), callback: (value) => { if (typeof value === "string") callback(value); } }); }
function loraRowMenuItems(node, row) {
    const groupRows = node.dynamicRows.filter((item) => item.value.group_id === row.value.group_id);
    const index = groupRows.indexOf(row);
    const move = (offset) => {
        const other = groupRows[index + offset];
        if (!other) return;
        const currentIndex = node.dynamicRows.indexOf(row);
        const otherIndex = node.dynamicRows.indexOf(other);
        [node.dynamicRows[currentIndex], node.dynamicRows[otherIndex]] = [node.dynamicRows[otherIndex], node.dynamicRows[currentIndex]];
        node.rebuildDynamic();
    };
    return [
        { content: row.value.on === false ? "On" : "Off", callback: () => { row.value.on = !row.value.on; node.setDirtyCanvas?.(true, true); } },
        { content: "Move up", disabled: index <= 0, callback: () => move(-1) },
        { content: "Move down", disabled: index < 0 || index >= groupRows.length - 1, callback: () => move(1) },
        null,
        { content: "Delete", callback: () => { node.dynamicRows = node.dynamicRows.filter((item) => item !== row); node.rebuildDynamic(); } },
    ];
}
function showLoraRowMenu(event, node, row) {
    event?.preventDefault?.();
    event?.stopPropagation?.();
    new LiteGraph.ContextMenu(loraRowMenuItems(node, row), { event, title: "LORA WIDGET", className: "dark", scale: Math.max(1, app.canvas?.ds?.scale ?? 1) });
}

class GroupListWidget {
    constructor(groups) { this.name = "dynamic_groups"; this.type = "custom"; this.value = { key: "dynamic_groups", version: 1, groups: normalizeGroups({ groups }) }; this.options = {}; }
    computeSize() { return [0, 0]; }
    serializeValue() { return { key: "dynamic_groups", version: 1, groups: normalizeGroups(this.value) }; }
    draw() {}
}
class RouteWidget {
    constructor(node, value, options = {}) {
        this.node = node;
        this.name = options.name || "dynamic_route";
        this.label = options.label || "Weight Auto Route";
        this.property = options.property || "dynamicRoute";
        this.statusProperty = options.statusProperty || "_routeStatus";
        this.type = "custom";
        this.value = { key: this.name, route: Math.max(0, Math.min(16, Number(value?.route ?? value ?? 0) || 0)) };
        this.options = {};
        this.box = {};
    }
    computeSize() { return [0, 28]; }
    serializeValue() { return { key: this.name, route: this.value.route }; }
    draw(ctx, node, width, y) {
        const w = width - LEFT - RIGHT;
        this.box.row = [LEFT, y + 3, w, 20];
        const status = node[this.statusProperty] || (this.value.route ? `Route ${this.value.route} · waiting` : "Off");
        ctx.save();
        ctx.fillStyle = LiteGraph.WIDGET_BGCOLOR;
        ctx.strokeStyle = LiteGraph.WIDGET_OUTLINE_COLOR;
        round(ctx, LEFT, y + 3, w, 20);
        ctx.fillStyle = LiteGraph.WIDGET_TEXT_COLOR;
        ctx.textBaseline = "middle";
        ctx.beginPath();
        ctx.fillStyle = routeStatusColor(status);
        ctx.arc(LEFT + 10, y + 13, 4, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = LiteGraph.WIDGET_TEXT_COLOR;
        text(ctx, this.label, LEFT + 20, y + 13);
        text(ctx, trim(ctx, status, Math.max(80, width * 0.42)), width - RIGHT - 10, y + 13, "right");
        ctx.restore();
    }
    mouse(event, pos, node) {
        if (event.type !== "pointerdown" || !inside(pos, this.box.row)) return false;
        new LiteGraph.ContextMenu(routeMenuItems(node, this), {
            event,
            title: this.label,
        });
        return true;
    }
}
class OverallWidget {
    constructor(value) { this.name = "dynamic_overall"; this.type = "custom"; this.value = { key: "dynamic_overall", enabled: value?.enabled === true, target: Number(value?.target ?? 1.5) || 0 }; this.options = {}; this.box = {}; }
    computeSize() { return [0, 56]; }
    serializeValue() { return { ...this.value, key: "dynamic_overall" }; }
    draw(ctx, node, width, y) { const w = width - LEFT - RIGHT; this.box.toggle = [width - RIGHT - 28, y + 3, 28, 18]; this.box.target = [LEFT, y + 30, w, 20]; ctx.save(); ctx.textBaseline = "middle"; ctx.fillStyle = LiteGraph.WIDGET_TEXT_COLOR; text(ctx, "Overall Normalize", LEFT, y + 12); text(ctx, this.value.enabled ? "On" : "Off", width - RIGHT - 34, y + 12, "right"); toggle(ctx, width - RIGHT - 22, y + 6, this.value.enabled); ctx.fillStyle = LiteGraph.WIDGET_BGCOLOR; ctx.strokeStyle = LiteGraph.WIDGET_OUTLINE_COLOR; round(ctx, LEFT, y + 30, w, 20); ctx.fillStyle = LiteGraph.WIDGET_TEXT_COLOR; text(ctx, "Normalize Target", LEFT + 10, y + 40); text(ctx, this.value.target.toFixed(3), width - RIGHT - 10, y + 40, "right"); ctx.restore(); }
    mouse(event, pos, node) { if (event.type !== "pointerdown") return false; if (inside(pos, this.box.toggle)) { this.value.enabled = !this.value.enabled; node.setDirtyCanvas?.(true, true); return true; } if (inside(pos, this.box.target)) { app.canvas.prompt("Normalize Target", this.value.target, (v) => { const n = Number(v); if (Number.isFinite(n)) this.value.target = Math.max(0, n); node.setDirtyCanvas?.(true, true); }, event); return true; } return false; }
}
class GroupTitleWidget {
    constructor(group, editable) { this.group = group; this.editable = editable; this.name = `dynamic_title_${group.id}`; this.type = "custom"; this.value = ""; this.options = { serialize: false }; this.box = {}; }
    computeSize() { return [0, 25]; }
    draw(ctx, node, width, y) { this.box.title = [LEFT, y, width - LEFT - RIGHT - 30, 24]; this.box.remove = [width - RIGHT - 22, y + 3, 20, 18]; ctx.save(); ctx.textBaseline = "middle"; ctx.fillStyle = LiteGraph.WIDGET_TEXT_COLOR; ctx.font = `bold ${LiteGraph.NODE_TEXT_SIZE}px Arial`; text(ctx, this.group.title, LEFT, y + 12); ctx.font = `${LiteGraph.NODE_TEXT_SIZE}px Arial`; text(ctx, this.group.normalized ? `${this.group.mode.replace(" normalization", "")}: ${this.group.target.toFixed(2)}` : "No normalization", width - RIGHT - (this.editable ? 28 : 0), y + 12, "right"); if (this.editable) { ctx.fillStyle = "#d88686"; text(ctx, "×", width - RIGHT - 8, y + 12, "center"); } ctx.restore(); }
    mouse(event, pos, node) { if (event.type !== "pointerdown" || !this.editable) return false; if (inside(pos, this.box.remove)) { node.dynamicGroups = node.dynamicGroups.filter((group) => group.id !== this.group.id); node.rebuildDynamic(); return true; } if (inside(pos, this.box.title)) { app.canvas.prompt("Group name", this.group.title, (v) => { if (String(v || "").trim()) this.group.title = String(v).trim(); node.rebuildDynamic(); }, event); return true; } return false; }
}
class GroupSettingsWidget {
    constructor(group) { this.group = group; this.name = `dynamic_settings_${group.id}`; this.type = "custom"; this.value = ""; this.options = { serialize: false }; this.box = {}; }
    computeSize() { return [0, 48]; }
    draw(ctx, node, width, y) { const w = width - LEFT - RIGHT; this.box.target = [LEFT, y + 2, w, 20]; this.box.mode = [LEFT, y + 26, w, 20]; ctx.save(); ctx.textBaseline = "middle"; for (const [key, label, value, rowY] of [["target", `${this.group.title.replace(" LoRA", "")} Normalize Target`, this.group.target.toFixed(3), y + 2], ["mode", `${this.group.title.replace(" LoRA", "")} Normalize Mode`, this.group.mode, y + 26]]) { ctx.fillStyle = LiteGraph.WIDGET_BGCOLOR; ctx.strokeStyle = LiteGraph.WIDGET_OUTLINE_COLOR; round(ctx, LEFT, rowY, w, 20); ctx.fillStyle = LiteGraph.WIDGET_TEXT_COLOR; text(ctx, label, LEFT + 10, rowY + 10); text(ctx, value, width - RIGHT - 10, rowY + 10, "right"); } ctx.restore(); }
    mouse(event, pos, node) { if (event.type !== "pointerdown") return false; if (inside(pos, this.box.target)) { app.canvas.prompt("Normalize Target", this.group.target, (v) => { const n = Number(v); if (Number.isFinite(n)) this.group.target = Math.max(0, n); node.setDirtyCanvas?.(true, true); }, event); return true; } if (inside(pos, this.box.mode)) { new LiteGraph.ContextMenu(MODES, { event, title: "Normalize Mode", callback: (v) => { this.group.mode = v; node.setDirtyCanvas?.(true, true); } }); return true; } return false; }
}
function displayStrength(node, row) {
    const raw = Number(row?.value?.strength || 0);
    const active = (node.dynamicRows || []).filter((item) => item?.value?.on !== false && item?.value?.lora && Number(item.value.strength || 0) !== 0);
    const groupRows = active.filter((item) => item.value.group_id === row.value.group_id);
    const values = groupRows.map((item) => Number(item.value.strength || 0));
    let groupScale = 1;
    if (row.group.normalized && values.length) {
        if (row.group.mode === "RMS energy normalization") {
            const rms = Math.sqrt(values.reduce((sum, value) => sum + value * value, 0) / values.length);
            groupScale = rms ? Number(row.group.target || 0) / rms : 1;
        } else {
            const total = values.reduce((sum, value) => sum + Math.abs(value), 0);
            groupScale = total ? Number(row.group.target || 0) / total : 1;
        }
    }
    const preliminary = active.filter((item) => item.group?.normalized).map((item) => {
        const value = Number(item.value.strength || 0);
        const scale = item.group?.normalized ? (() => {
            const peers = active.filter((peer) => peer.value.group_id === item.value.group_id).map((peer) => Number(peer.value.strength || 0));
            if (item.group.mode === "RMS energy normalization") {
                const rms = Math.sqrt(peers.reduce((sum, peer) => sum + peer * peer, 0) / peers.length);
                return rms ? Number(item.group.target || 0) / rms : 1;
            }
            const total = peers.reduce((sum, peer) => sum + Math.abs(peer), 0);
            return total ? Number(item.group.target || 0) / total : 1;
        })() : 1;
        return value * scale;
    });
    const overall = node.dynamicOverall || {};
    const overallTotal = preliminary.reduce((sum, value) => sum + Math.abs(value), 0);
    const overallScale = overall.enabled && overallTotal ? Number(overall.target || 0) / overallTotal : 1;
    return raw * (row.group.normalized ? groupScale * overallScale : 1);
}
class LoraRowWidget {
    constructor(group, value = {}) { this.group = group; this.name = `dynamic_lora_${group.id}_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`; this.type = "custom"; this.value = { group_id: group.id, on: value.on !== false, lora: value.lora || null, strength: Number(value.strength ?? 1) }; this.options = {}; this.box = {}; }
    computeSize() { return [0, LiteGraph.NODE_WIDGET_HEIGHT]; }
    serializeValue() { return { ...this.value, group_id: this.group.id }; }
    draw(ctx, node, width, y, height) { const w = width - LEFT - RIGHT; const strengthW = this.group.normalized ? 112 : 68; const nameW = w - 26 - strengthW; this.box.toggle = [LEFT, y + 2, 24, height - 4]; this.box.name = [LEFT + 24, y + 2, nameW, height - 4]; this.box.strength = [LEFT + 24 + nameW, y + 2, strengthW, height - 4]; const actual = displayStrength(node, this); ctx.save(); ctx.fillStyle = LiteGraph.WIDGET_BGCOLOR; ctx.strokeStyle = LiteGraph.WIDGET_OUTLINE_COLOR; round(ctx, LEFT, y + 2, w, height - 4); if (this.value.on === false) ctx.globalAlpha = .45; toggle(ctx, LEFT + 4, y + 6, this.value.on); ctx.fillStyle = LiteGraph.WIDGET_TEXT_COLOR; ctx.textBaseline = "middle"; text(ctx, trim(ctx, this.value.lora || "None", nameW - 8), LEFT + 28, y + height / 2); text(ctx, this.group.normalized ? `${this.value.strength.toFixed(2)} → ${actual.toFixed(3)}` : this.value.strength.toFixed(2), LEFT + 24 + nameW + strengthW / 2, y + height / 2, "center"); ctx.restore(); }
    async mouse(event, pos, node) { if (event.type !== "pointerdown") return false; if (event.button === 2) { showLoraRowMenu(event, node, this); return true; } if (inside(pos, this.box.toggle)) { this.value.on = !this.value.on; node.setDirtyCanvas?.(true, true); return true; } if (inside(pos, this.box.name)) { chooseLora(event, await loras(), (v) => { this.value.lora = v; node.setDirtyCanvas?.(true, true); }); return true; } if (inside(pos, this.box.strength)) { app.canvas.prompt("Weight", this.value.strength, (v) => { const n = Number(v); if (Number.isFinite(n)) this.value.strength = n; node.setDirtyCanvas?.(true, true); }, event); return true; } return false; }
}
class AddLoraWidget { constructor(group) { this.group = group; this.name = `dynamic_add_${group.id}`; this.type = "custom"; this.value = ""; this.options = { serialize: false }; } computeSize() { return [0, LiteGraph.NODE_WIDGET_HEIGHT]; } draw(ctx, node, width, y, height) { ctx.save(); ctx.fillStyle = LiteGraph.WIDGET_BGCOLOR; ctx.strokeStyle = LiteGraph.WIDGET_OUTLINE_COLOR; round(ctx, LEFT, y + 2, width - LEFT - RIGHT, height - 4); ctx.fillStyle = LiteGraph.WIDGET_TEXT_COLOR; ctx.textBaseline = "middle"; text(ctx, "+ Add Lora", width / 2, y + height / 2, "center"); ctx.restore(); } async mouse(event, pos, node) { if (event.type !== "pointerdown") return false; chooseLora(event, await loras(), (v) => { node.dynamicRows.push(new LoraRowWidget(this.group, { lora: v })); node.rebuildDynamic(); }); return true; } }
class AddGroupWidget { constructor() { this.name = "dynamic_add_group"; this.type = "custom"; this.value = ""; this.options = { serialize: false }; } computeSize() { return [0, 28]; } draw(ctx, node, width, y, height) { ctx.save(); ctx.fillStyle = LiteGraph.WIDGET_BGCOLOR; ctx.strokeStyle = LiteGraph.WIDGET_OUTLINE_COLOR; round(ctx, LEFT, y + 2, width - LEFT - RIGHT, height - 4); ctx.fillStyle = LiteGraph.WIDGET_TEXT_COLOR; ctx.textBaseline = "middle"; text(ctx, "+ Add Group", width / 2, y + height / 2, "center"); ctx.restore(); } mouse(event, pos, node) { if (event.type !== "pointerdown") return false; const index = node.dynamicGroups.length + 1; const group = normalizeGroup({ id: `custom_${Date.now()}`, title: `New Group ${index}`, normalized: true }); node.dynamicGroups.push(group); node.rebuildDynamic(); return true; } }

function managed(widget) { const name = String(widget?.name || ""); return widget instanceof GroupListWidget || widget instanceof OverallWidget || widget instanceof GroupTitleWidget || widget instanceof GroupSettingsWidget || widget instanceof LoraRowWidget || widget instanceof AddLoraWidget || widget instanceof AddGroupWidget || (name.startsWith("dynamic_") && name !== "dynamic_state"); }
// ComfyUI's copy action serializes a node before constructing its duplicate.
// Dynamic LoRA rows are custom widgets rebuilt from node.dynamicRows, so export
// that state explicitly instead of relying on the transient widget list.
function serializeLoaderState(node) {
    const groups = normalizeGroups({ groups: node.dynamicGroups });
    const groupById = new Map(groups.map((group) => [group.id, group]));
    const overall = new OverallWidget(node.dynamicOverall).serializeValue();
    const route = Math.max(0, Math.min(16, Number(node.dynamicRoute || 0) || 0));
    const rows = (node.dynamicRows || [])
        .filter((row) => row instanceof LoraRowWidget && groupById.has(row.value?.group_id))
        .map((row) => ({
            group_id: row.value.group_id,
            on: row.value.on !== false,
            lora: row.value.lora || null,
            strength: Number(row.value.strength ?? 1),
        }));
    return [
        { key: "dynamic_groups", version: 1, groups },
        { key: "dynamic_route", route },
        overall,
        ...rows,
    ];
}
function dynamicStateWidget(node) { return (node.widgets || []).find((widget) => widget.name === "dynamic_state"); }
function readDynamicState(node) { const value = dynamicStateWidget(node)?.value; if (typeof value !== "string" || !value.trim()) return null; try { const state = JSON.parse(value); return state && typeof state === "object" ? state : null; } catch { return null; } }
function parseDynamicState(value) { if (typeof value !== "string" || !value.trim()) return null; try { const state = JSON.parse(value); return state && typeof state === "object" ? state : null; } catch { return null; } }
function writeDynamicState(node) { const widget = dynamicStateWidget(node); if (!widget || !node?.dynamicGroups) return; widget.value = JSON.stringify({ version: 1, groups: node.dynamicGroups, route: node.dynamicRoute || 0, overall: node.dynamicOverall || {}, loras: (node.dynamicRows || []).map((row) => ({ ...row.value })) }); }
function hideDynamicStateWidget(node) { const widget = dynamicStateWidget(node); if (!widget || widget._yebanStateWidgetHidden) return; widget.computeSize = () => [0, 0]; widget.draw = () => {}; widget._yebanStateWidgetHidden = true; }
function enableLoaderStateMirror(node) { if (node._yebanDynamicLoraStateMirror) return; const setDirty = node.setDirtyCanvas; node.setDirtyCanvas = function() { writeDynamicState(this); return setDirty?.apply(this, arguments); }; node._yebanDynamicLoraStateMirror = true; }
function hasLoraRows(values) { return Array.isArray(values) && values.some((value) => value?.group_id && "lora" in value); }
function loaderSetup(node, info) { node.serialize_widgets = true; hideDynamicStateWidget(node); const values = info?.widgets_values || []; const state = parseDynamicState(values[0]) || readDynamicState(node); const config = state ? { groups: state.groups } : values.find((v) => v?.key === "dynamic_groups"); const route = state ? { route: state.route } : values.find((v) => v?.key === "dynamic_route"); node.dynamicGroups = normalizeGroups(config); node.dynamicRoute = Math.max(0, Math.min(16, Number(route?.route ?? node.dynamicRoute ?? 0) || 0)); node.dynamicOverall = state?.overall || values.find((v) => v?.key === "dynamic_overall") || node.dynamicOverall || {}; const loras = state?.loras || values.filter((v) => v?.group_id && "lora" in v); node.dynamicRows = loras.map((v) => new LoraRowWidget(node.dynamicGroups.find((g) => g.id === v.group_id) || node.dynamicGroups[0], v)); enableLoaderStateMirror(node); node.rebuildDynamic = () => rebuildLoader(node); rebuildLoader(node); scheduleRouteSync(); }
function rebuildLoader(node) { const base = (node.widgets || []).filter((w) => !managed(w)); const config = new GroupListWidget(node.dynamicGroups); const groups = config.value.groups; const groupById = new Map(groups.map((group) => [group.id, group])); const rows = (node.dynamicRows || []).filter((row) => row instanceof LoraRowWidget && groupById.has(row.value.group_id)); for (const row of rows) row.group = groupById.get(row.value.group_id); node.dynamicGroups = groups; node.dynamicRows = rows; node.widgets = base; hideDynamicStateWidget(node); node.addCustomWidget(config); const route = new RouteWidget(node, node.dynamicRoute, { label: "Emit Auto Route" }); node.dynamicRoute = route.value.route; node.addCustomWidget(route); const overall = new OverallWidget(node.dynamicOverall); node.dynamicOverall = overall.value; node.addCustomWidget(overall); for (const group of groups) { node.addCustomWidget(new GroupTitleWidget(group, !["person", "style", "quality", "nsfw"].includes(group.id))); if (group.normalized) node.addCustomWidget(new GroupSettingsWidget(group)); for (const row of rows.filter((item) => item.value.group_id === group.id)) node.addCustomWidget(row); node.addCustomWidget(new AddLoraWidget(group)); } node.addCustomWidget(new AddGroupWidget()); writeDynamicState(node); const height = Math.max(220, Number(node.computeSize?.()[1]) || 220); node.setSize?.([390, height]); node.setDirtyCanvas?.(true, true); }

class PostOverallWidget { constructor(value) { this.name = "dynamic_post_overall"; this.type = "custom"; this.value = { key: this.name, enabled: value?.enabled === true, scale: Number(value?.scale ?? 1) }; this.options = {}; this.box = {}; } computeSize() { return [0, 56]; } serializeValue() { return { ...this.value }; } draw(ctx, node, width, y) { const w = width - LEFT - RIGHT; this.box.t = [width - RIGHT - 28, y + 3, 28, 18]; this.box.s = [LEFT, y + 30, w, 20]; ctx.save(); ctx.textBaseline = "middle"; ctx.fillStyle = LiteGraph.WIDGET_TEXT_COLOR; text(ctx, "Overall Adjustment", LEFT, y + 12); text(ctx, this.value.enabled ? "On" : "Off", width - RIGHT - 34, y + 12, "right"); toggle(ctx, width - RIGHT - 22, y + 6, this.value.enabled); ctx.fillStyle = LiteGraph.WIDGET_BGCOLOR; ctx.strokeStyle = LiteGraph.WIDGET_OUTLINE_COLOR; round(ctx, LEFT, y + 30, w, 20); ctx.fillStyle = LiteGraph.WIDGET_TEXT_COLOR; text(ctx, "Overall Scale", LEFT + 10, y + 40); text(ctx, this.value.scale.toFixed(3), width - RIGHT - 10, y + 40, "right"); ctx.restore(); } mouse(e,p,n) { if(e.type!=="pointerdown")return false; if(inside(p,this.box.t)){this.value.enabled=!this.value.enabled;n.setDirtyCanvas?.(true,true);return true;} if(inside(p,this.box.s)){app.canvas.prompt("Overall Scale",this.value.scale,(v)=>{const x=Number(v);if(Number.isFinite(x))this.value.scale=x;n.setDirtyCanvas?.(true,true);},e);return true;}return false;} }
class PostGroupWidget { constructor(group, value) { this.group=group; this.name=`dynamic_post_${group.id}`; this.type="custom"; this.value={key:this.name,group_id:group.id,enabled:value?.enabled!==false,scale:Number(value?.scale??1),mode:POST_MODES.includes(value?.mode)?value.mode:"No normalization",target:Number(value?.target??1)}; this.options={}; this.box={}; } computeSize(){return[0,108];} serializeValue(){return{...this.value};} draw(ctx,node,width,y){const w=width-LEFT-RIGHT;this.box.t=[width-RIGHT-28,y+3,28,18];ctx.save();ctx.textBaseline="middle";ctx.fillStyle=LiteGraph.WIDGET_TEXT_COLOR;ctx.font=`bold ${LiteGraph.NODE_TEXT_SIZE}px Arial`;text(ctx,this.group.title,LEFT,y+12);ctx.font=`${LiteGraph.NODE_TEXT_SIZE}px Arial`;text(ctx,this.value.enabled?`${this.value.mode} / x${this.value.scale.toFixed(2)}`:"Off",width-RIGHT-34,y+12,"right");toggle(ctx,width-RIGHT-22,y+6,this.value.enabled);const rows=[["scale","Scale multiplier",this.value.scale.toFixed(3)],["mode","Normalize mode",this.value.mode],["target","Normalize target",this.value.target.toFixed(3)]];this.box.rows={};for(let i=0;i<rows.length;i++){const [key,label,value]=rows[i],ry=y+30+i*24;this.box.rows[key]=[LEFT,ry,w,20];ctx.fillStyle=LiteGraph.WIDGET_BGCOLOR;ctx.strokeStyle=LiteGraph.WIDGET_OUTLINE_COLOR;round(ctx,LEFT,ry,w,20);ctx.fillStyle=LiteGraph.WIDGET_TEXT_COLOR;text(ctx,label,LEFT+10,ry+10);text(ctx,value,width-RIGHT-10,ry+10,"right");}ctx.restore();} mouse(e,p,n){if(e.type!=="pointerdown")return false;if(inside(p,this.box.t)){this.value.enabled=!this.value.enabled;n.setDirtyCanvas?.(true,true);return true;}for(const key of ["scale","target"]){if(inside(p,this.box.rows?.[key])){app.canvas.prompt(key==="scale"?"Scale multiplier":"Normalize target",this.value[key],v=>{const x=Number(v);if(Number.isFinite(x))this.value[key]=x;n.setDirtyCanvas?.(true,true);},e);return true;}}if(inside(p,this.box.rows?.mode)){new LiteGraph.ContextMenu(POST_MODES,{event:e,title:"Normalize Mode",callback:v=>{this.value.mode=v;n.setDirtyCanvas?.(true,true);}});return true;}return false;} }
function upstreamGroups(node) { const marked = node.properties?.dynamic_auto_route_origin; const source = marked != null ? findNodeEverywhere(marked) : resolveUpstreamNode(node); const config = source?.widgets?.find((widget) => widget.name === "dynamic_groups")?.value; return config ? normalizeGroups(config) : (source?.postGroups ? normalizeGroups({ groups: source.postGroups }) : null); }
function postSetup(node, info) { node.serialize_widgets=true; const values=info?.widgets_values||[]; const route=values.find(v=>v?.key==="dynamic_route"); const emitRoute=values.find(v=>v?.key==="dynamic_emit_route"); const savedGroups=values.find(v=>v?.key==="dynamic_groups"); node.dynamicRoute=Math.max(0,Math.min(16,Number(route?.route??node.dynamicRoute??0)||0)); node.dynamicEmitRoute=Math.max(0,Math.min(16,Number(emitRoute?.route??node.dynamicEmitRoute??0)||0)); node.postValues=Object.fromEntries(values.filter(v=>v?.key?.startsWith?.("dynamic_post_")).map(v=>[v.key,v])); node.postGroups=upstreamGroups(node)||(savedGroups?normalizeGroups(savedGroups):null)||node.postGroups||clone(DEFAULT_GROUPS); node.rebuildDynamicPost=()=>rebuildPost(node); rebuildPost(node); scheduleRouteSync(); }
function rebuildPost(node){const groups=upstreamGroups(node)||node.postGroups||clone(DEFAULT_GROUPS);node.postGroups=groups;node._postGroupSignature=JSON.stringify(groups.map(group=>[group.id,group.title]));const base=(node.widgets||[]).filter(w=>!(w instanceof PostOverallWidget)&&!(w instanceof PostGroupWidget)&&!(w instanceof RouteWidget)&&!(w instanceof GroupListWidget)&&!String(w?.name||"").startsWith("dynamic_post_")&&w?.name!=="dynamic_route"&&w?.name!=="dynamic_emit_route"&&w?.name!=="dynamic_groups");node.widgets=base;node.addCustomWidget(new GroupListWidget(groups));const route=new RouteWidget(node,node.dynamicRoute,{label:"Receive Auto Route"});node.dynamicRoute=route.value.route;node.addCustomWidget(route);const emitRoute=new RouteWidget(node,node.dynamicEmitRoute,{name:"dynamic_emit_route",label:"Emit Auto Route",property:"dynamicEmitRoute",statusProperty:"_emitRouteStatus"});node.dynamicEmitRoute=emitRoute.value.route;node.addCustomWidget(emitRoute);const overall=new PostOverallWidget(node.postValues?.dynamic_post_overall);node.postValues={...(node.postValues||{}),dynamic_post_overall:overall.value};node.addCustomWidget(overall);for(const group of groups){const key=`dynamic_post_${group.id}`,widget=new PostGroupWidget(group,node.postValues?.[key]);node.postValues[key]=widget.value;node.addCustomWidget(widget);}node.setSize?.([300,Math.max(200,node.computeSize?.()[1]||200)]);node.setDirtyCanvas?.(true,true);}
function schedulePostSync(node){const groups=upstreamGroups(node);const signature=groups&&JSON.stringify(groups.map(group=>[group.id,group.title]));if(!signature||signature===node._postGroupSignature||node._postSyncQueued)return;node._postSyncQueued=true;requestAnimationFrame(()=>{node._postSyncQueued=false;const current=upstreamGroups(node);const currentSignature=current&&JSON.stringify(current.map(group=>[group.id,group.title]));if(currentSignature&&currentSignature!==node._postGroupSignature)node.rebuildDynamicPost?.();});}

function graphLink(graph, linkId) { return graph?.links instanceof Map ? graph.links.get(linkId) : graph?.links?.[linkId]; }
function allGraphs() {
    const root = app.graph;
    if (!root) return [];
    const result = [];
    const visited = new Set();
    const visit = (graph) => {
        if (!graph || visited.has(graph)) return;
        visited.add(graph);
        result.push(graph);
        for (const node of graph._nodes || []) if (node?.subgraph) visit(node.subgraph);
    };
    visit(root);
    const registered = root._subgraphs || root.subgraphs;
    if (registered?.values) for (const graph of registered.values()) visit(graph);
    return result;
}
function allRouteNodes() { return allGraphs().flatMap((graph) => graph._nodes || []); }
function findNodeEverywhere(id) { return allRouteNodes().find((node) => String(node?.id) === String(id)) || null; }
function parentEntries(childGraph) {
    const entries = [];
    for (const graph of allGraphs()) {
        for (const node of graph._nodes || []) if (node?.subgraph === childGraph) entries.push({ graph, node });
    }
    return entries;
}
function uniqueParent(childGraph) {
    if (childGraph === app.graph) return { root: true, graph: null, node: null };
    const entries = parentEntries(childGraph);
    return entries.length === 1 ? entries[0] : null;
}
function graphChain(graph) {
    const chain = [];
    const seen = new Set();
    let current = graph;
    while (current && !seen.has(current)) {
        seen.add(current);
        chain.push(current);
        if (current === app.graph) break;
        const parent = uniqueParent(current);
        if (!parent) return null;
        current = parent.graph;
    }
    return chain;
}
function resolveFromInput(graph, input, visited = new Set()) {
    if (!graph || !input || input.link == null) return null;
    const key = `${graph.id || "root"}:${input.link}`;
    if (visited.has(key)) return null;
    visited.add(key);
    const link = graphLink(graph, input.link);
    if (!link) return null;
    if (Number(link.origin_id) === -10) {
        const parent = uniqueParent(graph);
        const parentInput = parent?.node?.inputs?.[link.origin_slot];
        return parent ? resolveFromInput(parent.graph, parentInput, visited) : null;
    }
    const source = graph.getNodeById?.(link.origin_id);
    if (!source) return null;
    if (isRouteNode(source)) return source;
    if (source.subgraph) {
        const port = source.subgraph.outputs?.[link.origin_slot];
        for (const internalLinkId of port?.linkIds || []) {
            const resolved = resolveFromInput(source.subgraph, { link: internalLinkId }, visited);
            if (resolved) return resolved;
        }
    }
    if (source.type === "Reroute" || source.inputs?.length === 1) return resolveFromInput(graph, source.inputs?.[0], visited);
    return null;
}
function resolveUpstreamNode(node) { const index = stackInputIndex(node); return index >= 0 ? resolveFromInput(node.graph, node.inputs[index]) : null; }
function sameConnection(graph, sourceNode, sourceSlot, targetNode, targetSlot) {
    const linkId = targetNode?.inputs?.[targetSlot]?.link;
    const link = linkId != null ? graphLink(graph, linkId) : null;
    return !!link && String(link.origin_id) === String(sourceNode.id) && Number(link.origin_slot) === Number(sourceSlot);
}
function connectNode(sourceNode, sourceSlot, targetNode, targetSlot) {
    if (sameConnection(sourceNode.graph, sourceNode, sourceSlot, targetNode, targetSlot)) return { ok: true };
    if (targetNode?.inputs?.[targetSlot]?.link != null) return { ok: false, reason: "manual link exists" };
    sourceNode.connect?.(sourceSlot, targetNode, targetSlot);
    return sameConnection(sourceNode.graph, sourceNode, sourceSlot, targetNode, targetSlot) ? { ok: true } : { ok: false, reason: "connection failed" };
}
function bridgeName(route) { return `Yeban LoRA Route ${route}`; }
function ensureSubgraphOutput(childGraph, sourceNode, sourceSlot, route) {
    const name = bridgeName(route);
    let port = childGraph.outputs?.find((item) => item.name === name && item.type === "LORA_STACK");
    if (!port) port = childGraph.addOutput?.(name, "LORA_STACK");
    if (!port) return { ok: false, reason: "cannot create subgraph output" };
    const outputIndex = childGraph.outputs.indexOf(port);
    const internalLinks = port.linkIds || [];
    const matches = internalLinks.some((id) => { const link = graphLink(childGraph, id); return link && String(link.origin_id) === String(sourceNode.id) && Number(link.origin_slot) === Number(sourceSlot); });
    if (!matches && internalLinks.length) return { ok: false, reason: "subgraph output occupied" };
    if (!matches) port.connect?.(sourceNode.outputs?.[sourceSlot], sourceNode);
    const parent = uniqueParent(childGraph);
    if (!parent) return { ok: false, reason: "multiple subgraph instances" };
    return { ok: true, node: parent.node, slot: outputIndex, graph: parent.graph };
}
function ensureSubgraphInput(childGraph, route) {
    const name = bridgeName(route);
    let port = childGraph.inputs?.find((item) => item.name === name && item.type === "LORA_STACK");
    if (!port) {
        const compatible = (childGraph.inputs || []).filter((item) => item.type === "LORA_STACK");
        if (compatible.length === 1) port = compatible[0];
    }
    if (!port) port = childGraph.addInput?.(name, "LORA_STACK");
    if (!port) return { ok: false, reason: "cannot create subgraph input" };
    const parent = uniqueParent(childGraph);
    if (!parent) return { ok: false, reason: "multiple subgraph instances" };
    return { ok: true, port, node: parent.node, slot: childGraph.inputs.indexOf(port), graph: parent.graph };
}
function connectViaPort(port, targetNode, targetSlot) {
    const graph = allGraphs().find((item) => item.inputs?.includes(port));
    const portSlot = graph?.inputs?.indexOf(port) ?? -1;
    const existingId = targetNode?.inputs?.[targetSlot]?.link;
    const existing = existingId != null ? graphLink(targetNode.graph, existingId) : null;
    if (existing && Number(existing.origin_id) === -10 && Number(existing.origin_slot) === portSlot) return { ok: true };
    if (existingId != null) return { ok: false, reason: "manual link exists" };
    port.connect?.(targetNode.inputs?.[targetSlot], targetNode);
    return targetNode?.inputs?.[targetSlot]?.link != null ? { ok: true } : { ok: false, reason: "internal subgraph link failed" };
}
function connectAcrossGraphs(sourceNode, sourceSlot, targetNode, targetSlot, route) {
    if (sourceNode.graph === targetNode.graph) return connectNode(sourceNode, sourceSlot, targetNode, targetSlot);
    const sourceChain = graphChain(sourceNode.graph);
    const targetChain = graphChain(targetNode.graph);
    if (!sourceChain || !targetChain) return { ok: false, reason: "multiple subgraph instances" };
    const common = sourceChain.find((graph) => targetChain.includes(graph));
    if (!common) return { ok: false, reason: "no common parent graph" };
    let currentNode = sourceNode;
    let currentSlot = sourceSlot;
    let currentGraph = sourceNode.graph;
    while (currentGraph !== common) {
        const bridged = ensureSubgraphOutput(currentGraph, currentNode, currentSlot, route);
        if (!bridged.ok) return bridged;
        currentNode = bridged.node;
        currentSlot = bridged.slot;
        currentGraph = bridged.graph;
    }
    const downward = targetChain.slice(0, targetChain.indexOf(common)).reverse();
    let connector = { kind: "node", node: currentNode, slot: currentSlot, graph: common };
    for (const childGraph of downward) {
        const input = ensureSubgraphInput(childGraph, route);
        if (!input.ok) return input;
        const external = connector.kind === "node"
            ? connectNode(connector.node, connector.slot, input.node, input.slot)
            : connectViaPort(connector.port, input.node, input.slot);
        if (!external.ok) return external;
        connector = { kind: "port", port: input.port, graph: childGraph };
    }
    return connector.kind === "node"
        ? connectNode(connector.node, connector.slot, targetNode, targetSlot)
        : connectViaPort(connector.port, targetNode, targetSlot);
}
function stackInputIndex(node, routeIndex = 1) {
    const expected = routeIndex <= 1 ? "lora_weight_record" : `lora_weight_record${routeIndex}`;
    const named = node.inputs?.findIndex((input) => input.name === expected) ?? -1;
    if (named >= 0) return named;
    if (routeIndex <= 1) return node.inputs?.findIndex((input) => input.type === "LORA_STACK") ?? -1;
    const stackInputs = (node.inputs || []).map((input, index) => ({ input, index })).filter(({ input }) => input.type === "LORA_STACK");
    return stackInputs[routeIndex - 1]?.index ?? -1;
}
function stackOutputIndex(node) { return node.outputs?.findIndex((output) => output.name === "LoRA Weight Record" || output.type === "LORA_STACK") ?? -1; }
function isLoaderNode(node) { return node?.comfyClass === LOADER || node?.comfyClass === LOADER_V2 || node?.comfyClass === KREA2_FUNCTIONAL_MATRIX_LOADER_V2 || node?.type === LOADER || node?.type === LOADER_V2 || node?.type === KREA2_FUNCTIONAL_MATRIX_LOADER_V2; }
function isPostNode(node) { return node?.comfyClass === POST || node?.comfyClass === KREA2_FUNCTIONAL_POST_V3 || node?.type === POST || node?.type === KREA2_FUNCTIONAL_POST_V3; }
function isKrea2MatrixPost(node) { return node?.comfyClass === KREA2_FUNCTIONAL_POST_V3 || node?.type === KREA2_FUNCTIONAL_POST_V3; }
function isRouteNode(node) { return isLoaderNode(node) || isPostNode(node); }
function routeNodes() { return allRouteNodes().filter(isRouteNode); }
function routeSourceEntries() {
    const nodes = routeNodes();
    const loaders = nodes.filter(isLoaderNode);
    const posts = nodes.filter(isPostNode);
    return [
        ...loaders.map((node) => ({ node, route: Number(node.dynamicRoute || 0), statusProperty: "_routeStatus" })),
        ...posts.map((node) => ({ node, route: Number(node.dynamicEmitRoute || 0), statusProperty: "_emitRouteStatus" })),
    ];
}
function routeStatusColor(status) {
    const value = String(status || "");
    if (/conflict|loop|failed|occupied|not found|multiple instances|missing|blocked/.test(value)) return "#e26d6d";
    if (/manual/.test(value)) return "#d9ad57";
    if (/connected/.test(value)) return "#65c987";
    if (/enabled|emit/i.test(value)) return "#68a9e8";
    return "#777";
}
function graphLabel(graph) {
    if (!graph || graph === app.graph) return "main graph";
    const parent = uniqueParent(graph);
    return parent?.node?.title || parent?.node?.type || graph.name || "subgraph";
}
function sourceLabel(source) { return `${graphLabel(source?.graph)} #${source?.id ?? "?"}`; }
function routeMenuItems(node, widget) {
    const apply = (route) => {
        widget.value.route = route;
        node[widget.property] = route;
        node[widget.statusProperty] = route ? `Route ${route} · waiting` : "Off";
        scheduleRouteSync();
        node.setDirtyCanvas?.(true, true);
    };
    const current = Number(widget.value.route || 0);
    const emitting = widget.property === "dynamicEmitRoute" || (widget.property === "dynamicRoute" && isLoaderNode(node));
    const entries = routeSourceEntries();
    const items = [{ content: current === 0 ? "✓ Off  [current]" : "Off", callback: () => apply(0) }];
    for (let route = 1; route <= 16; route++) {
        const sources = entries.filter((entry) => entry.route === route).map((entry) => entry.node);
        let state;
        if (emitting) {
            const others = sources.filter((source) => String(source.id) !== String(node.id));
            if (current === route && !others.length) state = "current emitter";
            else if (others.length === 1) state = `occupied · ${sourceLabel(others[0])}`;
            else if (others.length > 1) state = `multiple sources conflict · ${others.length}`;
            else state = "idle";
        } else {
            const usable = sources.filter((source) => String(source.id) !== String(node.id) && !routeDependsOn(source, node));
            if (sources.length > 1) state = `multiple sources conflict · ${sources.length}`;
            else if (sources.length === 1 && !usable.length) state = "loop unusable";
            else if (usable.length === 1) state = `${current === route ? "current" : "available"} · ${sourceLabel(usable[0])}`;
            else state = "no emitter";
            if (current === route && node[widget.statusProperty]) state = `current · ${String(node[widget.statusProperty]).replace(/^Route\s*\d+\s*·\s*/, "")}`;
        }
        const prefix = current === route ? "✓" : /conflict|loop|occupied/.test(state) ? "!" : /idle|no emitter/.test(state) ? "○" : "●";
        items.push({ content: `${prefix} Route ${route}  [${state}]`, callback: () => apply(route) });
    }
    return items;
}
function setRouteStatus(node, status, property = "_routeStatus") { if (node[property] === status) return; node[property] = status; node.setDirtyCanvas?.(true, true); }
function postReceiveEntries(post) {
    if (!isKrea2MatrixPost(post)) {
        return [{ routeIndex: 1, route: Number(post.dynamicRoute || 0), statusProperty: "_routeStatus", originProperty: "dynamic_auto_route_origin" }];
    }
    return Array.from({ length: 8 }, (_, index) => {
        const routeIndex = index + 1;
        const route = Number(post.dynamicRoutes?.[index] ?? post[`dynamicRoute${routeIndex}`] ?? (routeIndex === 1 ? post.dynamicRoute : 0) ?? 0);
        return {
            routeIndex,
            route,
            statusProperty: `_routeStatus${routeIndex}`,
            originProperty: `dynamic_auto_route_origin_${routeIndex}`,
        };
    });
}
function reachesNode(start, target) {
    if (!start || !target) return false;
    const queue = [start];
    const visited = new Set();
    while (queue.length) {
        const current = queue.shift();
        if (!current || visited.has(current.id)) continue;
        visited.add(current.id);
        if (String(current.id) === String(target.id)) return true;
        for (const output of current.outputs || []) {
            for (const linkId of output.links || []) {
                const link = graphLink(current.graph, linkId);
                const next = link ? current.graph?.getNodeById?.(link.target_id) : null;
                if (next && !visited.has(next.id)) queue.push(next);
            }
        }
    }
    return false;
}
function routeDependsOn(start, target) {
    const visited = new Set();
    const queue = [start];
    while (queue.length) {
        const current = queue.shift();
        if (!current || visited.has(current.id)) continue;
        if (String(current.id) === String(target.id)) return true;
        visited.add(current.id);
        for (const [key, origin] of Object.entries(current.properties || {})) {
            if (key.startsWith("dynamic_auto_route_origin") && origin != null) {
                const next = findNodeEverywhere(origin);
                if (next && !visited.has(next.id)) queue.push(next);
            }
        }
    }
    return false;
}
function syncRoutes() {
    if (routeSyncRunning) return;
    routeSyncRunning = true;
    try {
        const nodes = routeNodes();
        const loaders = nodes.filter(isLoaderNode);
        const posts = nodes.filter(isPostNode);
        const sources = [
            ...loaders.map((node) => ({ node, route: Number(node.dynamicRoute || 0), statusProperty: "_routeStatus" })),
            ...posts.map((node) => ({ node, route: Number(node.dynamicEmitRoute || 0), statusProperty: "_emitRouteStatus" })),
        ];
        const byRoute = new Map();
        for (const source of sources) {
            if (source.route > 0) byRoute.set(source.route, [...(byRoute.get(source.route) || []), source.node]);
        }
        for (const source of sources) {
            setRouteStatus(source.node, !source.route ? "Off" : byRoute.get(source.route)?.length > 1 ? `Route ${source.route} · conflict` : `Route ${source.route} · enabled`, source.statusProperty);
        }
        for (const post of posts) for (const receive of postReceiveEntries(post)) {
            const route = receive.route;
            const inputIndex = stackInputIndex(post, receive.routeIndex);
            const input = inputIndex >= 0 ? post.inputs[inputIndex] : null;
            const link = input?.link != null ? graphLink(post.graph, input.link) : null;
            const sourceId = link?.origin_id;
            const markedSource = post.properties?.[receive.originProperty];
            const routeSources = route > 0 ? (byRoute.get(route) || []) : [];
            const candidates = routeSources.filter((source) => String(source.id) !== String(post.id) && !reachesNode(post, source) && !routeDependsOn(source, post));
            const target = candidates.length === 1 ? candidates[0] : null;
            const targetId = target?.id;
            const resolvedSource = link ? resolveFromInput(post.graph, input) : null;
            const currentIsAuto = markedSource != null && !!link && (!resolvedSource || String(markedSource) === String(resolvedSource.id));
            const currentSourceId = resolvedSource?.id ?? sourceId;

            if (markedSource != null && !link) delete post.properties[receive.originProperty];

            if ((!route || routeSources.length !== 1 || candidates.length !== 1 || (currentIsAuto && String(currentSourceId) !== String(targetId))) && currentIsAuto) {
                post.disconnectInput?.(inputIndex);
                if (post.properties) delete post.properties[receive.originProperty];
            }
            const refreshedInput = inputIndex >= 0 ? post.inputs[inputIndex] : null;
            const refreshedLink = refreshedInput?.link != null ? graphLink(post.graph, refreshedInput.link) : null;
            if (!route) { setRouteStatus(post, "Off", receive.statusProperty); continue; }
            if (routeSources.length > 1) { setRouteStatus(post, `Route ${route} · conflict`, receive.statusProperty); continue; }
            if (routeSources.length === 1 && !candidates.length) { setRouteStatus(post, `Route ${route} · loop blocked`, receive.statusProperty); continue; }
            if (!target) { setRouteStatus(post, refreshedLink ? `Route ${route} · manual link exists` : `Route ${route} · waiting`, receive.statusProperty); continue; }
            if (refreshedLink) {
                const refreshedSource = resolveFromInput(post.graph, refreshedInput);
                const sameSource = String(refreshedSource?.id ?? refreshedLink.origin_id) === String(targetId);
                setRouteStatus(post, sameSource ? `Route ${route} · ${post.properties?.[receive.originProperty] != null ? "connected" : "manual link"}` : `Route ${route} · manual link exists`, receive.statusProperty);
                if (sameSource) schedulePostSync(post);
                continue;
            }
            const outputIndex = stackOutputIndex(target);
            if (inputIndex < 0 || outputIndex < 0) { setRouteStatus(post, `Route ${route} · port missing`, receive.statusProperty); continue; }
            const connected = connectAcrossGraphs(target, outputIndex, post, inputIndex, route);
            if (!connected.ok) { setRouteStatus(post, `Route ${route} · ${connected.reason}`, receive.statusProperty); continue; }
            post.properties ||= {};
            post.properties[receive.originProperty] = target.id;
            setRouteStatus(post, `Route ${route} · connected`, receive.statusProperty);
            schedulePostSync(post);
        }
    } finally {
        routeSyncRunning = false;
    }
}
function scheduleRouteSync() { if (routeSyncQueued) return; routeSyncQueued = true; requestAnimationFrame(() => { routeSyncQueued = false; syncRoutes(); }); }
globalThis.__yebanScheduleKrea2LoraRouteSync = scheduleRouteSync;

function scheduleKrea2MatrixPostRefresh(node, info = null) {
    if (!isKrea2MatrixPost(node) || node._krea2MatrixPostRefreshQueued) return;
    node._krea2MatrixPostRefreshQueued = true;
    requestAnimationFrame(() => {
        node._krea2MatrixPostRefreshQueued = false;
        const setup = globalThis.__yebanKrea2MatrixPostSetup;
        const rebuild = globalThis.__yebanKrea2MatrixPostRebuild;
        globalThis.__yebanKrea2MatrixPostSync?.(node);
        if (info && typeof setup === "function") setup(node, info?.widgets_values || []);
        else if (typeof rebuild === "function") rebuild(node);
        scheduleRouteSync();
    });
}
function krea2MatrixPostHasRawRouteWidgets(node) {
    if (!isKrea2MatrixPost(node)) return false;
    return (node.widgets || []).some((widget) => {
        const name = String(widget?.name || "");
        return widget?.type !== "custom" && (/^dynamic_route(_\d+)?$/.test(name) || name === "dynamic_emit_route");
    });
}
function krea2MatrixPostConnectionAffectsGroups(node, args) {
    const helper = globalThis.__yebanKrea2MatrixPostConnectionAffectsGroups;
    if (typeof helper === "function") return helper(node, args);
    const [type, index, , , ioSlot] = Array.from(args || []);
    if (type === LiteGraph.OUTPUT || type === "output") return false;
    const slot = ioSlot || ((type === LiteGraph.INPUT || type === "input") ? node.inputs?.[index] : null);
    return slot?.type === "LORA_STACK" || String(slot?.name || "").startsWith("lora_weight_record");
}

function installLoader(type,data){if(data.name!==LOADER||type.prototype._dynamicGroups)return;type.prototype._dynamicGroups=true;const created=type.prototype.onNodeCreated,configured=type.prototype.configure,nodeSerialize=type.prototype.serialize,refresh=type.prototype.refreshComboInNode,getSlot=type.prototype.getSlotInPosition,getMenu=type.prototype.getSlotMenuOptions,connected=type.prototype.onConnectionsChange;type.prototype.onNodeCreated=function(){created?.apply(this,arguments);loaderSetup(this,{});void loras();};type.prototype.configure=function(info){const stateValue=typeof info?.widgets_values?.[0]==="string"?info.widgets_values[0]:"";configured?.call(this,{...info,widgets_values:[stateValue]});requestAnimationFrame(()=>loaderSetup(this,info));};type.prototype.serialize=function(){writeDynamicState(this);return nodeSerialize?.apply(this,arguments);};type.prototype.refreshComboInNode=function(defs){refresh?.apply(this,arguments);void loras(true);};type.prototype.onConnectionsChange=function(){connected?.apply(this,arguments);scheduleRouteSync();};type.prototype.getSlotInPosition=function(canvasX,canvasY){const slot=getSlot?.apply(this,arguments);if(slot)return slot;let widget=null;for(const item of this.widgets||[]){if(!item.last_y)return; if(canvasY>this.pos[1]+item.last_y){widget=item;continue;}break;}return widget instanceof LoraRowWidget?{widget,output:{type:"LORA WIDGET"}}:slot;};type.prototype.getSlotMenuOptions=function(slot){if(slot?.widget instanceof LoraRowWidget){showLoraRowMenu(lastCanvasPointerEvent,this,slot.widget);return undefined;}return getMenu?.apply(this,arguments);};}
function installPost(type,data){if(data.name!==POST||type.prototype._dynamicPost)return;type.prototype._dynamicPost=true;const created=type.prototype.onNodeCreated,configured=type.prototype.configure,connected=type.prototype.onConnectionsChange,draw=type.prototype.onDrawForeground;type.prototype.onNodeCreated=function(){created?.apply(this,arguments);postSetup(this,{});};type.prototype.configure=function(info){configured?.call(this,{...info,widgets_values:[]});requestAnimationFrame(()=>postSetup(this,info));};type.prototype.onConnectionsChange=function(){connected?.apply(this,arguments);schedulePostSync(this);scheduleRouteSync();};type.prototype.onDrawForeground=function(ctx){draw?.apply(this,arguments);schedulePostSync(this);};}
function installKrea2MatrixPost(type,data){if(data.name!==KREA2_FUNCTIONAL_POST_V3||type.prototype._commonKrea2MatrixPost)return;type.prototype._commonKrea2MatrixPost=true;const created=type.prototype.onNodeCreated,configured=type.prototype.configure,connected=type.prototype.onConnectionsChange,draw=type.prototype.onDrawForeground;type.prototype.onNodeCreated=function(){created?.apply(this,arguments);scheduleKrea2MatrixPostRefresh(this,{widgets_values:[]});};type.prototype.configure=function(info){configured?.call(this,arguments[0]);scheduleKrea2MatrixPostRefresh(this,info);};type.prototype.onConnectionsChange=function(){connected?.apply(this,arguments);if(krea2MatrixPostConnectionAffectsGroups(this,arguments))scheduleKrea2MatrixPostRefresh(this);else globalThis.__yebanKrea2MatrixPostSync?.(this);scheduleRouteSync();};type.prototype.onDrawForeground=function(ctx){draw?.apply(this,arguments);if(krea2MatrixPostHasRawRouteWidgets(this))scheduleKrea2MatrixPostRefresh(this);};}
app.registerExtension({name:EXTENSION,setup(){void loras();},beforeRegisterNodeDef(type,data){installLoader(type,data);installPost(type,data);installKrea2MatrixPost(type,data);}});
