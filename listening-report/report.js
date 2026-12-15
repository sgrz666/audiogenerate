"use strict";

const data = window.listeningReport;
const byId = id => document.getElementById(id);
const fmt = (n, digits = 3) => typeof n === "number" ? n.toFixed(digits) : "—";
const pct = n => typeof n === "number" ? `${fmt(n * 100, 2)}%` : "—";
const count = n => typeof n === "number" ? n.toLocaleString("zh-CN") : "—";

function el(tag, attributes = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  for (const child of children.flat()) {
    if (child !== null && child !== undefined) node.append(child);
  }
  return node;
}

function table(headers, records) {
  return el("div", { class: "table-scroll", tabindex: "0", role: "region", "aria-label": headers[0] },
    el("table", { class: "numerical" },
      el("thead", {}, el("tr", {}, headers.map(label => el("th", { scope: "col" }, label)))),
      el("tbody", {}, records.map(([title, ...cells]) => el("tr", {}, el("th", { scope: "row" }, title),
        cells.map(cell => el("td", {}, cell)))))));
}

function sourceLinks(items) {
  return el("div", { class: "sources" }, items.map(([title, href]) => el("a", { href }, title)));
}

function track(item, gt = false) {
  const notes = [
    typeof item.sec === "number" && `${fmt(item.sec, 2)} 秒`,
    typeof item.cer === "number" && `CER ${pct(item.cer)}`,
    typeof item.sim === "number" && `声纹 ${fmt(item.sim)}`,
    typeof item.mos === "number" && `MOS ${fmt(item.mos, 2)}`,
    typeof item.seed === "number" && `seed ${item.seed}`,
  ].filter(Boolean);
  const player = item.src ? el("audio", { controls: "", preload: "none", src: item.src, "aria-label": item.label })
    : el("p", { class: "meta" }, item.missing || "该阶段未保留音频。");
  return el("article", { class: gt ? "track gt" : "track" }, el("strong", {}, item.label),
    notes.length ? el("p", { class: "meta" }, notes.join(" · ")) : null,
    item.transcript ? el("p", { class: "fine" }, item.cer === undefined ? item.transcript : `ASR：${item.transcript}`) : null,
    player);
}

function optionsSelect(label, entries, grow = false) {
  const select = el("select");
  entries.forEach(([value, name]) => select.add(new Option(name, value)));
  return [el("label", { class: grow ? "grow" : "" }, label, select), select];
}

function casePicker(container, cases, { compare = false, start = 0 } = {}) {
  const choices = cases.map((c, i) => [i, `${c.text}${c.seed !== undefined ? ` · seed ${c.seed}` : ""}`]);
  const [caseLabel, selector] = optionsSelect("选择句子", choices, true);
  const modeOptions = compare ? [["core", "GT / Base / SFT / GROW / LoCA"], ["main", "全部主实验"], ["all", "主实验和消融"]] : [];
  const [modeLabel, mode] = optionsSelect("显示版本", modeOptions);
  selector.selectedIndex = start;
  const prev = el("button", { type: "button", "aria-label": "上一句" }, "‹");
  const next = el("button", { type: "button", "aria-label": "下一句" }, "›");
  const reading = el("div", { class: "reading", "aria-live": "polite" });
  const grid = el("div", { class: "grid" });
  container.append(el("div", { class: "toolbar" }, caseLabel, compare ? modeLabel : null, prev, next), reading, grid);

  function render() {
    const index = selector.selectedIndex;
    const row = cases[index];
    prev.disabled = index === 0;
    next.disabled = index === cases.length - 1;
    reading.replaceChildren(el("span", { class: "meta" },
      [`${index + 1} / ${cases.length}`, row.id, row.role ? `音色 ${row.role}` : "",
       row.kind === "hard" ? "独立困难句" : row.kind === "validation" ? "HSK 留出真题" : "",
       row.seed !== undefined ? `seed ${row.seed}` : ""].filter(Boolean).join(" · ")),
      el("p", { class: "text" }, row.text), row.hint ? el("span", { class: "fine" }, row.hint) : null);
    const missing = row.kind === "hard" ? "编写难句没有同句真人录音。" : "这一条没有可核验的同句真人录音。";
    const selected = compare && mode.value !== "all" ? row.tracks.slice(0, mode.value === "core" ? 4 : 8) : row.tracks;
    grid.replaceChildren(track({ label: "GT · 同句真人录音", src: row.gt, missing }, true), ...selected.map(item => track(item)));
  }

  function move(offset) {
    selector.selectedIndex += offset;
    render();
  }

  selector.addEventListener("change", render);
  mode.addEventListener("change", render);
  prev.addEventListener("click", () => move(-1));
  next.addEventListener("click", () => move(1));
  render();
}

const weights = {
  cer: "内容", speaker: "音色", number: "数字", speaking_rate: "语速", prosody: "停顿", naturalness: "自然度",
};

function rlConfiguration(info) {
  const c = info.config;
  const loc = info.loca;
  const nft = info.nft;
  const stages = Object.entries(info.schedules).map(([name, values]) =>
    `${name} · ${Object.entries(values).map(([key, value]) => `${weights[key] || key} ${fmt(value * 100, 1)}%`).join(" / ")}`);
  return [
    `${c.rl_algorithm} · ${info.mode} · ${count(info.parameters)} 参数 · LR ${c.learning_rate.toExponential()}`,
    `${info.steps}/${info.totalSteps} 步实际更新 · ${c.prompts_per_step} 题/步 × 每题 ${c.rollout.group_size} 候选 · ${info.groups} 条 rollout · ${info.content}/${info.totalSteps} 步有组内内容信号`,
    `采样 CFG ${c.rollout.cfg} · σ ${c.rollout.sigma} · temperature ${c.rollout.temperature} · ${c.rollout.flow_steps} 步去噪 · 解码上限 ${c.rollout.max_decode_steps} · prompt seed ${c.rollout.prompt_seed} · 训练 seed ${c.seed}`,
    `${info.replay} · ${info.reduction} · ${info.scheduler} · ${c.std_mode}`,
    loc.use_local_credit || loc.use_thresholds ? `LoCA α ${loc.alpha} · m⁺ ${loc.m_plus} · m⁻ ${loc.m_minus} · ρ ${loc.rho} · β ${loc.beta} · 局部信用 ${loc.use_local_credit ? "开启" : "关闭"} · 双侧阈值 ${loc.use_thresholds ? "开启" : "关闭"}` : null,
    c.rl_algorithm === "diffusion_nft" ? `NFT β ${nft.nft_beta} · 参考约束 ${nft.kl_beta} · decay type ${nft.decay_type} · EMA ${nft.use_ema ? "开启" : "关闭"}` : `GROW 参考约束 β ${c.grow.beta}`,
    ...stages,
  ].filter(Boolean);
}

function configBox(title, entries, evidence) {
  return el("section", { class: "config" }, el("h4", {}, title), entries.map(entry => el("p", {}, entry)), sourceLinks(evidence));
}

casePicker(byId("latest-listen"), data.latest.cases, { compare: true });
byId("latest-table").append(table(["实验配置", "Micro CER ↓", "ERes2Net ↑", "CAM++ ↑", "整体 / 有效语速", "停顿 ↑", "Distill-MOS ↑", "RTF ↓", "峰值 GPU"],
  data.latest.experiments.map(({ code, title, result: m, info }) => [`${code} · ${title}`, pct(m.micro_cer),
    fmt(m.eres2net_sim, 4), fmt(m.campplus_sim, 4), `${fmt(m.overall_cpm, 1)} / ${fmt(m.active_cpm, 1)}`,
    fmt(m.pause_score, 4), fmt(m.naturalness_mos), fmt(m.mean_rtf, 2), info.peak ? `${fmt(info.peak)} GB` : "—"])));

data.latest.experiments.forEach(e => {
  const entries = [e.desc, ...(e.info.config ? rlConfiguration(e.info) : [
    "与其他组共用 14 条留出评测、音色 A 克隆输入和随机种子 71。"])];
  byId("latest-configs").append(configBox(`${e.code} · ${e.title}`, entries, e.evidence));
});

const interval = (m, key, percent = false) => m.interval_95pct[key].map(n => percent ? pct(n) : fmt(n, 5)).join(" 至 ");
byId("intervals").append(el("p", { class: "fine" }, "14 句按句簇 Bootstrap，1,500 次重采样。E1_vs_E0 以 E0 为对照，其余组以 E1 为对照。CER 区间以百分点显示。"),
  table(["配对组", "Δ CER", "Δ ERes2Net", "Δ CAM++", "Δ 严重错误率"],
    Object.entries(data.latest.paired).map(([name, m]) => [name, interval(m, "delta_micro_cer", true),
      interval(m, "delta_eres2net_sim"), interval(m, "delta_campplus_sim"), interval(m, "delta_severe_rate", true)])));

const verification = byId("engineering-content");
const modules = ["ar", "dit", "head", "other_head"];
const vector = d => d ? modules.map(key => fmt(d[key], 4)).join(" / ") : "—";
verification.append(table(["验证组", "参数", "更新 / 总步数", "末步梯度 AR / DiT / Head / 其他", "参数变化 L2", "峰值 GPU"],
  data.engineering.map(({ title, info }) => [title, count(info.parameters), `${info.steps} / ${info.totalSteps}`,
    vector(info.grad), vector(info.delta), `${fmt(info.peak)} GB`])));
verification.append(el("p", { class: "fine" }, "各运行的冻结模型与参考模型检查均通过。full 的 Stop Head 和 LM Head 不经过本轮流损失。多卡 DDP 尚未做实测。"));

function rolloutList(items) {
  const grid = el("div", { class: "grid" }, items.map(([label, src]) => track({ label, src })));
  return el("details", {}, el("summary", {}, `训练采样 · ${items.length} 段`), el("div", { class: "details-body" }, grid));
}

data.engineering.forEach(({ title, info, cases, rollouts, evidence }) => {
  const panel = el("div", { class: "details-body" }, configBox(title, rlConfiguration(info), evidence));
  if (cases.length) casePicker(panel, cases);
  else panel.append(el("p", { class: "fine" }, "该运行保留了工程验收指标，未落盘配对试听。"));
  if (rollouts.length) panel.append(rolloutList(rollouts));
  verification.append(el("details", {}, el("summary", {}, title), panel));
});

const studyDescriptions = [
  "官方 Ming 0.5B，使用与各模型角色相同的参考音色。",
  "加载历史 A/B/C 领域 SFT，各自用于相应评测角色。",
  "每个训练文本生成两个种子，过门槛后保留最高奖励候选，再调用官方 SFT（67 步）。",
  "官方 Base 初始化，在线 GROW 风格 LoRA。",
  "A/B/C SFT 初始化，在线 GROW 风格 LoRA。",
  "A/B/C SFT 初始化，LoCA 局部信用和双侧回归阈值。",
  "A/B/C SFT 初始化，DiffusionNFT 正负速度分支与采样策略滑动更新。",
];

byId("exam-results").append(table(["历史组别", "P1 CER", "87 条子集 CER", "困难集 CER", "困难集漏字", "困难集严重错误",
  "全量 CAM++", "全量 MOS"],
  data.exam.experiments.map(e => [`${e.code} · ${e.title}`, pct(e.result.p1.cer), pct(e.result.clean.cer), pct(e.result.hard.cer),
    e.result.hard.deletions, `${e.result.hard.severe}/36`, fmt(e.report.camplus_cosine_measured, 4), fmt(e.report.mos_measured)])));
data.exam.experiments.forEach((e, i) => {
  const c = e.info;
  const train = e.trainingConfig;
  const result = e.training;
  byId("exam-configs").append(configBox(`${e.code} · ${e.title}`, [
    studyDescriptions[i],
    `评测 seed ${c.seeds.join(" / ")} · ${c.nfe} 步去噪 · patch 上限 ${c.generation_patch_cap} · ${e.result.all.count} 条 · ${e.result.all.edits}/${e.result.all.chars} 字符错误`,
    i > 2 ? `主干 q/k/v/o LoRA rank ${c.rank} · 学习率 ${train.lr.toExponential()} · 每句 ${train.group_size} 次采样 · ${train.groups_per_update} 组梯度累积 · ${result.updates}/${train.updates_requested} 步实际更新 · ${count(result.rollouts)} 条 rollout` : null,
    i > 2 ? `组内内容有区分度 ${count(result.groups_with_content_signal)}/${count(result.groups)} 组 · LoRA 参数 ${count(result.lora_parameters)} · 检查点重载 ${result.checkpoint_reloaded ? "通过" : "未核验"}` : null,
    i > 2 ? "奖励权重 · 内容 40% / 音色 20% / 语速 20% / 停顿 15% / 自动自然度 5%" : null,
  ].filter(Boolean), e.evidence));
});
byId("exam-refs").append(el("div", { class: "grid" }, data.exam.references.map(item => track(item))));
casePicker(byId("exam-listen"), data.exam.cases, { start: data.exam.cases.findIndex(r => r.id === "hard-end-05") });

byId("sft-references").append(...[
  ["A", "HSK4-1_Q01_U03"], ["B", "HSK5-3_Q13_U02"], ["C", "HSK6-3_Q16_U01"],
].map(([role, id]) => track({ label: `GT · ${role} 音色 · ${id}`, src: `../wyr/audio/references/${id}.wav` }, true)));
const tinyRoot = "../wyr/audio/ming_tiny_sft/本轮训练与验证成果";
byId("sft-clones").append(...[
  ["Tiny Base", "tiny_training_1129/holdout_base", "可直接采用"],
  ["Tiny SFT", "tiny_training_1129/holdout_sft", "可直接采用"],
  ["Tiny LoRA", "tiny_lora_1129/holdout_sft", "可直接采用"],
  ["Ming 0.5B 对照", "tiny_training_1129/ming05_holdout", "需局部修复"],
].map(([label, directory, verdict]) => track({
  label, seed: 29, src: `${tinyRoot}/${directory}/stress07_29.wav`, transcript: `人工听评 · ${verdict}`,
})));

data.legacy.forEach(run => {
  const { baseline: base, candidate: tuned } = run.report;
  const panel = el("div", { class: "details-body" }, el("p", {},
    `同一留出集 ${base.clips} 条。Micro CER ${pct(base.cer)} → ${pct(tuned.cer)}，训练用声纹 ${fmt(base.sim, 4)} → ${fmt(tuned.sim, 4)}。`),
    sourceLinks(run.evidence));
  casePicker(panel, run.cases);
  panel.append(rolloutList(run.rollouts));
  byId("legacy-content").append(el("details", {}, el("summary", {}, run.id), panel));
});

const formatPhase = {
  P0: "短句冒烟", P1: "零样本横向评测", P2: "原生与回退控制", P2b: "控制 v2",
  P2bPausePilot: "停顿试跑", P2bPilot: "控制校准试跑", P2plus: "控制扩展", P3: "跨种子重复",
};

byId("baseline-metrics").append(table(["批次 / 配置", "成功 / 总计", "平均 CER", "音色相似度", "字/分", "RTF", "峰值显存"],
  Object.entries(data.baseline.metrics).flatMap(([phase, models]) => models.map(m => [
    `${phase} · ${m.config_id}`, `${m.n_ok}/${m.n_rows}`, pct(m.mean_cer), fmt(m.mean_spk_sim),
    fmt(m.mean_chars_per_min, 1), fmt(m.mean_rtf, 2), `${fmt(m.max_peak_vram_gib, 2)} GiB`,
  ]))));

const plusContent = byId("plus-content");
plusContent.append(table(["配置", "模式", "样本", "语速单调等级", "匹配 GT 误差（字/分）", "平均 CER"],
  Object.entries(data.baseline.plusRate).map(([name, m]) => [name, m.control_mode, m.n,
    m.strictly_monotonic_levels, fmt(m.gt_match_mae_cpm, 2), pct(m.mean_cer)])));
casePicker(plusContent, data.baseline.plusCases);
byId("repeat-content").append(el("p", { class: "fine" }, "从 P3 日志按同一文本与音色分组。组内计算语速的总体标准差，再跨组取均值。"),
  table(["配置", "文本 × 音色组", "成功生成数", "平均组内标准差（字/分）"],
    data.baseline.repeats.map(r => [r.id, r.groups, r.draws, fmt(r.avgStd, 2)])));

const baseline = byId("baseline-content");
baseline.append(el("div", { class: "grid" }, data.baseline.refs.map(item => track(item, true))));
const [phaseLabel, phase] = optionsSelect("批次", Object.keys(data.baseline.phases).map(name => [name, `${name} · ${formatPhase[name]}`]));
const [modelLabel, model] = optionsSelect("模型", []);
const [sampleLabel, sample] = optionsSelect("可播样本", [], true);
const baselineOutput = el("div");
baseline.append(el("div", { class: "toolbar" }, phaseLabel, modelLabel, sampleLabel), baselineOutput);

function baselineTrack() {
  const chosen = data.baseline.phases[phase.value][model.selectedIndex];
  const item = chosen.clips[sample.selectedIndex];
  baselineOutput.replaceChildren(el("p", { class: "fine" },
    `日志 ${chosen.rows} 条，成功 ${chosen.ok} 条，本地可播 ${chosen.clips.length} 条。`),
    item ? el("div", { class: "grid" }, track(item)) : el("p", { class: "fine" }, "本地未找到这批的匹配录音。"),
    sourceLinks([["配置及逐条状态", chosen.evidence]]));
}

function baselineSamples() {
  const chosen = data.baseline.phases[phase.value][model.selectedIndex];
  sample.replaceChildren(...chosen.clips.map((item, i) =>
    new Option(`${item.label} · ${item.transcript || ""}`, i)));
  sample.disabled = !chosen.clips.length;
  baselineTrack();
}

function baselineModels() {
  model.replaceChildren(...data.baseline.phases[phase.value].map((m, i) => new Option(m.id, i)));
  baselineSamples();
}

phase.addEventListener("change", baselineModels);
model.addEventListener("change", baselineSamples);
sample.addEventListener("change", baselineTrack);
baselineModels();

document.addEventListener("play", event => {
  if (!(event.target instanceof HTMLAudioElement)) return;
  for (const audio of document.querySelectorAll("audio")) {
    if (audio !== event.target && !audio.paused) audio.pause();
  }
}, true);
