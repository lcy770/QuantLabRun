const $ = id => document.getElementById(id);
const numeric = new Intl.NumberFormat('zh-CN');
const fmt = value => value == null ? '—' : numeric.format(value);
const fixed = value => value == null ? '—' : value.toFixed(4);
const clock = value => value ? value.replace('T', ' ').slice(11, 19) : '—';
const pools = {csi300: '沪深300', csi500: '中证500'};
const tones = {csi300: '#4383d5', csi500: '#12916e'};
const randomOrigin = 'http://127.0.0.1:4192';
const validationOrigin = 'http://127.0.0.1:4193';
const matchedOrigin = 'http://127.0.0.1:4194';
const detailOrigin = 'http://127.0.0.1:4195';
const matchedModels = {recent: '固定库 PPO', history: '动态库 PPO', pure_random: '纯随机'};
const pollDelay = 15000;
const state = {data: null, matched: null, current: null, training: 'history', page: 1, pageCount: 1, request: 0, factorKey: ''};

function el(tag, text, cls) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}

function niceStep(span) {
  const rough = span / 4;
  const scale = 10 ** Math.floor(Math.log10(rough));
  return ([1, 2, 2.5, 5, 10].find(item => item >= rough / scale) || 10) * scale;
}

function bindChart(id) {
  const canvas = $(id);
  const ctx = canvas.getContext('2d');
  let data = {series: [], title: '', xTitle: '批次'};
  let mouse = null;

  function draw() {
    const bounds = canvas.getBoundingClientRect();
    const width = bounds.width;
    const height = bounds.height;
    if (!width || !height) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.font = '11px system-ui, Microsoft YaHei UI';
    const visible = data.series.flatMap(series => series.points);
    if (!visible.length) {
      ctx.fillStyle = '#63758b';
      ctx.textAlign = 'center';
      ctx.fillText('暂无已提交的图表数据', width / 2, height / 2);
      return;
    }
    const left = 44, right = width - 13, top = 13, bottom = height - 37;
    const minX = Math.min(...visible.map(p => p[0]));
    const maxX = Math.max(minX + 1, ...visible.map(p => p[0]));
    const min = Math.min(0, ...visible.map(p => p[1]));
    const max = Math.max(0, ...visible.map(p => p[1]));
    let step = niceStep(max - min || 1);
    if (data.integerAxis) step = Math.max(1, step);
    const yMin = Math.floor(min / step) * step;
    const yMax = Math.max(yMin + step, Math.ceil(max / step) * step);
    const toX = value => left + (value - minX) / (maxX - minX) * (right - left);
    const toY = value => bottom - (value - yMin) / (yMax - yMin) * (bottom - top);
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (let y = yMin; y <= yMax + step / 500; y += step) {
      const yy = toY(y);
      ctx.strokeStyle = Math.abs(y) < step / 500 ? '#b3c3d4' : '#e9eff6';
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(left, yy); ctx.lineTo(right, yy); ctx.stroke();
      ctx.fillStyle = '#64778e';
      ctx.fillText(numeric.format(Number(y.toPrecision(6))), left - 6, yy);
    }
    ctx.textAlign = 'center';
    const ticks = new Set();
    for (let i = 0; i <= 4; i++) ticks.add(Math.round(minX + (maxX - minX) * i / 4));
    for (const x of ticks) if (x <= Math.max(...visible.map(p => p[0]))) {
      ctx.fillText(fmt(x), toX(x), bottom + 12);
    }
    ctx.fillText(data.xTitle, (left + right) / 2, height - 6);
    for (const series of data.series) {
      if (!series.points.length) continue;
      ctx.strokeStyle = series.color;
      ctx.fillStyle = series.color;
      ctx.lineWidth = series.width || 2;
      ctx.lineJoin = 'round';
      ctx.beginPath();
      series.points.forEach(([x, y], i) => i ? ctx.lineTo(toX(x), toY(y)) : ctx.moveTo(toX(x), toY(y)));
      ctx.stroke();
      if (series.points.length <= 12) for (const [x, y] of series.points) {
        ctx.beginPath(); ctx.arc(toX(x), toY(y), 2.65, 0, 2 * Math.PI); ctx.fill();
      }
    }
    if (mouse == null || mouse < left || mouse > right) return;
    const points = data.series.filter(s => s.tooltip !== false && s.points.length).map(s => {
      const point = s.points.reduce((best, item) => Math.abs(toX(item[0]) - mouse) < Math.abs(toX(best[0]) - mouse) ? item : best);
      return [s.label, point, s.color];
    });
    if (!points.length) return;
    const selected = points[0][1][0];
    const xx = toX(selected);
    ctx.strokeStyle = '#8b9fb5';
    ctx.lineWidth = .8;
    ctx.beginPath(); ctx.moveTo(xx, top); ctx.lineTo(xx, bottom); ctx.stroke();
    for (const [, [x, y], color] of points) {
      ctx.fillStyle = color;
      ctx.beginPath(); ctx.arc(toX(x), toY(y), 3, 0, 2 * Math.PI); ctx.fill();
    }
    const lines = ['第 ' + fmt(selected) + ' 批', ...points.map(([label, point]) =>
      label + '  ' + (data.integerAxis ? fmt(point[1]) : Number(point[1].toFixed(4))))];
    const boxW = Math.max(...lines.map(line => ctx.measureText(line).width)) + 20;
    const boxX = Math.min(right - boxW, Math.max(left, xx + 7));
    const boxY = top + 3;
    ctx.fillStyle = '#17283de8';
    ctx.beginPath(); ctx.roundRect(boxX, boxY, boxW, lines.length * 17 + 8, 5); ctx.fill();
    ctx.textAlign = 'left'; ctx.fillStyle = '#f1f7fd';
    lines.forEach((line, i) => ctx.fillText(line, boxX + 10, boxY + 12 + i * 17));
  }

  canvas.addEventListener('pointermove', event => { mouse = event.offsetX; draw(); });
  canvas.addEventListener('pointerleave', () => { mouse = null; draw(); });
  new ResizeObserver(draw).observe(canvas);
  return config => {
    data = config;
    canvas.setAttribute('aria-label', config.title);
    draw();
  };
}

const rewardChart = bindChart('reward-chart');
const secondaryChart = bindChart('secondary-chart');
const miningChart = bindChart('mining-chart');

function trainSeries(run, key, label, color, integerAxis = false) {
  const raw = run.points.filter(pt => Number.isFinite(pt[key])).map(pt => [pt.batch, pt[key]]);
  const smoothed = raw.map(([batch], i) => {
    const slice = raw.slice(Math.max(0, i - 6), i + 1);
    return [batch, slice.reduce((total, pair) => total + pair[1], 0) / slice.length];
  });
  const series = raw.length >= 8 ? [
    {label, points: raw, color: color + '70', width: 1},
    {label, points: smoothed, color, tooltip: false}
  ] : [{label, points: raw, color}];
  return {series, title: run.label + ' · ' + label, xTitle: run.device === 'CPU' ? '新增联合训练批次' : '联合训练批次', integerAxis};
}

function renderTraining() {
  if (!state.data) return;
  const parent = $('training-tabs');
  for (const run of state.data.training) {
    let button = parent.querySelector('[data-run="' + run.id + '"]');
    if (!button) {
      button = el('button', null, 'run');
      button.type = 'button';
      button.dataset.run = run.id;
      const title = el('span', null, 'run-title');
      title.append(el('strong', run.label), el('span', run.device));
      const stats = el('span', null, 'run-state');
      stats.append(el('span'), el('span', null, 'run-count'));
      button.append(title, stats);
      button.addEventListener('click', () => { state.training = run.id; renderTraining(); });
      parent.append(button);
    }
    button.setAttribute('aria-pressed', String(state.training === run.id));
    button.querySelector('.run-state').firstElementChild.textContent = run.phase;
    button.querySelector('.run-count').textContent = fmt(run.batches) + (run.target ? ' / ' + run.target : '') + ' 批';
  }
  const selected = state.data.training.find(run => run.id === state.training);
  $('train-label').textContent = selected.label + ' · ' + selected.device;
  $('train-note').textContent = '本分支标签截至 ' + selected.cutoff + (selected.device === 'CPU' ? ' · 母模型标签截至 11 月 25 日' : '');
  rewardChart(trainSeries(selected, 'reward', 'PPO 平均回报', '#427fca'));
  const metric = $('train-metric').value;
  const label = metric === 'qualified' ? '下层新增合格因子' : '上层组合 IC';
  secondaryChart(trainSeries(selected, metric, label, '#12916e', false));
}

function miningArm() {
  const model = $('mining-model').value;
  return model === 'random' ? state.matched?.random : state.data?.mining.find(arm => arm.id === model);
}

function renderGates() {
  const gates = state.current?.gates || state.matched?.gates;
  if (gates) {
    $('validation-gates').textContent = '首检和复测须同时达到 · IC ≥ ' + gates.ic.toFixed(2)
      + ' · RankIC ≥ ' + gates.rank_ic.toFixed(2) + ' · ICIR ≥ ' + gates.icir.toFixed(2)
      + ' · 覆盖率 ≥ ' + (100 * gates.coverage).toFixed(0) + '%';
  }
}

function renderMiningTotals(arm) {
  const summary = state.current?.models[arm.id === 'random' ? 'pure_random' : arm.id];
  $('hero-scope').textContent = arm.label + (summary?.latest ? ' · 首检统计截至 ' + clock(summary.latest) : '');
  $('hero-batches').textContent = fmt(arm.batches ?? summary?.batches);
  $('hero-unique').textContent = fmt(summary?.first_unique);
  $('current-model-retest').hidden = arm.id === 'random';
  const mature = state.current?.rows.flatMap(item => {
    const first = item.periods[0];
    const result = first.counts?.[arm.id];
    return result ? [pools[item.pool] + ' 窗口 ' + item.window + ' 复测达标 ' + fmt(result.passed)
      + ' 个（首检达标 ' + fmt(item.first[arm.id]) + ' 个）'] : [];
  }) || [];
  $('current-model-results').textContent = arm.label + ' · ' +
    (mature.length ? mature.join(' · ') : '等待该模型的成熟复测记录');
}

function renderMining() {
  const arm = miningArm();
  if (!arm) return;
  renderMiningTotals(arm);
  $('mining-note').textContent = '当前单模型全量 · ' + arm.phase + (arm.latest ? ' · 最近落盘 ' + clock(arm.latest)
    + ' · 初筛去重 ' + fmt(arm.unique) + ' 个' : '');
  miningChart({series: Object.keys(pools).map(pool => ({label: pools[pool], color: tones[pool],
      points: arm.curves[pool] || []})), title: '累计发现的去重公式，按股票池', xTitle: '当前模型的挖掘批次', integerAxis: true});
  const board = $('window-chart');
  const revision = [arm.id, arm.batches, $('pool').value, $('windows').value].join('|');
  if (board.dataset.revision === revision) return;
  board.dataset.revision = revision;
  if (!arm.windows.some(row => row.batches > 0)) {
    board.replaceChildren(el('p', '当前模型尚无已落盘的挖掘窗口', 'empty'));
    return;
  }
  const max = Math.max(1, ...arm.windows.map(row => row.passed));
  const titles = el('div', null, 'window-row');
  titles.append(el('span'), el('span', pools.csi300, 'window-label'), el('span', pools.csi500, 'window-label'));
  const rows = [...new Set(arm.windows.map(row => row.window))].map(window => {
    const line = el('div', null, 'window-row');
    line.append(el('span', window, 'win-title'));
    for (const pool of Object.keys(pools)) {
      const current = arm.windows.find(row => row.pool === pool && row.window === window);
      if (!current || !current.batches) { line.append(el('span', '—', 'window-label')); continue; }
      const label = pools[pool] + ' 窗口 ' + window + '，首检达标 ' + fmt(current.passed);
      const control = el('button', null, 'window-bar');
      control.type = 'button';
      control.title = label;
      control.setAttribute('aria-label', label);
      control.setAttribute('aria-pressed', String($('windows').value === current.name));
      const track = el('span', null, 'bar-track');
      const bar = el('i', null, pool === 'csi300' ? 'blue' : 'green');
      bar.style.width = (100 * current.passed / max) + '%';
      track.append(bar);
      control.append(track, el('b', fmt(current.passed)));
      control.addEventListener('click', () => {
        $('pool').value = pool;
        windowOptions(current.name);
        resetFactors();
        $('factors').scrollIntoView({block: 'start'});
      });
      line.append(control);
    }
    return line;
  });
  board.replaceChildren(titles, ...rows);
}

function windowOptions(requested = $('windows').value) {
  const input = $('windows');
  const rows = miningArm()?.windows.filter(item => item.pool === $('pool').value && item.batches > 0) || [];
  const revision = rows.map(item => item.name).join('|');
  if (input.dataset.revision !== revision) {
    input.dataset.revision = revision;
    input.replaceChildren(...rows.map(item => new Option(item.window, item.name)));
    if (!rows.length) input.add(new Option('暂无窗口', ''));
  }
  input.disabled = !rows.length;
  if (rows.some(row => row.name === requested)) input.value = requested;
}

function resetFactors() {
  state.page = 1;
  state.factorKey = '';
  state.request++;
  $('factor-context').textContent = '正在读取所选窗口…';
  $('pagination').hidden = true;
  emptyFactors('正在读取达标因子');
  renderMining();
  loadFactors();
}

function jumpToFactors(model, pool, task) {
  $('mining-model').value = model;
  $('pool').value = pool;
  $('search').value = '';
  windowOptions(task);
  resetFactors();
  $('factors').scrollIntoView({block: 'start'});
}

function emptyFactors(message) {
  const cell = el('td', message, 'empty');
  cell.colSpan = 7;
  const row = el('tr');
  row.append(cell);
  $('factor-rows').replaceChildren(row);
}

async function loadFactors() {
  const arm = miningArm();
  const task = $('windows').value;
  const query = $('search').value.trim();
  if (!arm) return;
  if (!task) {
    state.request++;
    state.factorKey = '';
    $('factor-context').textContent = arm.label + ' · ' + arm.phase;
    $('pagination').hidden = true;
    emptyFactors('当前股票池暂无可检验的挖掘结果');
    return;
  }
  const window = arm.windows.find(item => item.name === task);
  const key = [arm.id, task, state.page, query, window?.batches].join('|');
  if (state.factorKey === key) return;
  state.factorKey = key;
  const request = ++state.request;
  try {
    const params = new URLSearchParams({model: arm.id, task, page: state.page, q: query});
    const origin = arm.id === 'random' ? randomOrigin : '';
    const response = await fetch(origin + '/api/factors?' + params.toString(), {
      cache: 'no-store', signal: AbortSignal.timeout(5500)
    });
    if (!response.ok) throw Error(response.status);
    const result = await response.json();
    if (request !== state.request) return;
    const review = result.window?.review?.join(' 至 ') || '—';
    const windowLabel = result.window?.window || window?.window || task;
    $('factor-context').textContent = arm.label + ' · ' + pools[$('pool').value] + ' 窗口 ' + windowLabel
      + ' · 全量 ' + fmt(result.window?.batches) + ' 批 · 首检 ' + review + ' · 检验 ' + fmt(result.window?.reviewed)
      + ' 个 · 达标 ' + fmt(result.window?.passed) + ' 个';
    state.page = result.page;
    state.pageCount = result.pages;
    $('pagination').hidden = !result.total;
    $('factor-total').textContent = (query ? '匹配 ' : '共 ') + fmt(result.total) + ' 个因子';
    $('page').textContent = result.page + ' / ' + result.pages;
    $('previous').disabled = result.page === 1;
    $('next').disabled = result.page >= result.pages;
    if (!result.rows.length) { emptyFactors(query ? '没有匹配的达标因子' : '该窗口暂无达标因子'); return; }
    $('factor-rows').replaceChildren(...result.rows.map(item => {
      const row = el('tr');
      const formula = el('td', null, 'formula-cell');
      const link = el('a', item.formula);
      const href = detailOrigin + item.href;
      link.href = href; link.target = '_blank'; link.rel = 'noopener'; link.title = item.formula;
      formula.append(link);
      const action = el('td');
      const arrow = el('a', '查看公式 ↗', 'button');
      arrow.href = href; arrow.target = '_blank'; arrow.rel = 'noopener';
      action.append(arrow);
      const direction = item.direction === 1 ? '+1' : '−1';
      row.append(formula, el('td', direction, item.direction === 1 ? 'positive' : 'negative'),
        el('td', fixed(item.metrics.ic)), el('td', fixed(item.metrics.rank_ic)), el('td', fixed(item.metrics.icir)),
        el('td', item.metrics.coverage == null ? '—' : (100 * item.metrics.coverage).toFixed(1) + '%'), action);
      return row;
    }));
  } catch {
    if (request !== state.request) return;
    state.factorKey = '';
    $('factor-context').textContent = '暂时无法读取因子列表，稍后重试。';
  }
}

function countAndYield(count, attempts) {
  return fmt(count) + '（' + (attempts ? (100 * count / attempts).toFixed(2) + '%' : '—') + '）';
}

function renderComparisonLive(delayed = false) {
  const models = state.data?.mining;
  if (!models?.length) {
    $('comparison-live').textContent = delayed ? '全量挖掘连接暂时中断' : '正在读取全量挖掘进度…';
    return;
  }
  const counts = models.map(arm => matchedModels[arm.id] + ' ' + fmt(arm.batches)
    + ' 批（' + clock(arm.latest) + ' 落盘）');
  $('comparison-live').textContent = (delayed ? '全量挖掘读取延迟 · 最近收到 · ' : '全量挖掘 · ') + counts.join(' · ');
}

function renderLiveWindows(delayed = false) {
  const model = $('live-model').value;
  const pool = $('live-pool').value;
  const arm = state.data?.mining.find(item => item.id === model);
  const status = $('live-windows-status');
  const body = $('live-window-rows');
  if (!arm?.batches) {
    status.textContent = delayed ? '实时挖掘连接暂时中断' : '等待当前模型的挖掘记录';
    if (body.dataset.revision) {
      const row = el('tr');
      const message = el('td', '等待挖掘记录', 'empty');
      message.colSpan = 4;
      row.append(message);
      body.replaceChildren(row);
      delete body.dataset.revision;
    }
    return;
  }
  status.textContent = (delayed ? '读取延迟 · ' : '') + matchedModels[model] + ' · ' + pools[pool]
    + ' · 两池合计 ' + fmt(arm.batches) + ' 批 · 最近落盘 ' + clock(arm.latest);
  const revision = [model, pool, arm.batches].join('|');
  if (body.dataset.revision === revision) return;
  body.dataset.revision = revision;
  body.replaceChildren(...arm.windows.filter(item => item.pool === pool).map(item => {
    const row = el('tr');
    const windowCell = el('th', item.window);
    windowCell.scope = 'row';
    const passed = el('td', fmt(item.passed));
    if (item.passed) {
      const link = el('a', fmt(item.passed));
      link.href = '#factors';
      link.setAttribute('aria-label', '查看窗口 ' + item.window + ' 的 ' + fmt(item.passed) + ' 个首检达标因子');
      link.addEventListener('click', event => {
        event.preventDefault();
        jumpToFactors(model, pool, item.name);
      });
      passed.replaceChildren(link);
    }
    row.append(windowCell, el('td', fmt(item.batches)), el('td', fmt(item.reviewed)), passed);
    return row;
  }));
}

function renderComparison() {
  const info = state.matched;
  if (!info?.rows.length) return;
  const capped = info.random?.phase === '已完成' && info.random.batches === info.paired_batches;
  $('comparison-status').textContent = '三组各 ' + fmt(info.paired_batches) + ' 批 · 每组共 '
    + fmt(info.attempts_per_model) + ' 次搜索 · 同窗口、同种子'
    + (capped ? ' · 纯随机预算已用完，配对范围已确定' : '');
  const pool = $('comparison-pool').value;
  const rows = info.rows.filter(item => item.pool === pool);
  const tbody = $('comparison-rows');
  const showStages = $('comparison-stages').checked;
  const signature = [pool, info.updated, showStages].join('|');
  if (tbody.dataset.signature === signature) return;
  tbody.dataset.signature = signature;
  const attempts = rows.reduce((sum, row) => sum + row.attempts, 0);
  const total = (arm, metric) => rows.reduce((sum, row) => sum + row.models[arm][metric], 0);
  const arms = Object.keys(matchedModels);
  $('comparison-lead').textContent = pools[pool] + ' · 每组 ' + fmt(attempts) + ' 次搜索 · 首检达标数（窗口合计） · '
    + arms.map(arm => matchedModels[arm] + ' ' + countAndYield(total(arm, 'passed'), attempts)).join(' · ');
  $('comparison-diagnostics').textContent = arms.map(arm => matchedModels[arm] + ' 初筛 ' + fmt(total(arm, 'discovered'))
    + ' 个、进入首检 ' + fmt(total(arm, 'reviewed')) + ' 个、平均组合 RankIC '
    + fixed(rows.length ? total(arm, 'rank_ic') / rows.length : null)).join(' · ');
  tbody.replaceChildren(...rows.map(item => {
    const row = el('tr');
    const cells = arms.map(arm => el('td', countAndYield(item.models[arm].passed, item.attempts)));
    if (item.models.pure_random.passed && info.random.batches === info.paired_batches) {
      const button = el('a', cells[2].textContent);
      button.href = '#factors';
      button.title = '查看该窗口的随机搜索达标因子';
      button.addEventListener('click', event => {
        event.preventDefault();
        jumpToFactors('random', item.pool, item.task);
      });
      cells[2].replaceChildren(button);
    }
    if (showStages) {
      cells.forEach((cell, i) => {
        const result = item.models[arms[i]];
        cell.append(el('small', '初筛 ' + fmt(result.discovered)
          + ' · 进入首检 ' + fmt(result.reviewed), 'stage-count'));
      });
    }
    row.append(el('th', item.window), el('td', fmt(item.attempts)), ...cells);
    row.firstChild.scope = 'row';
    return row;
  }));
}

async function refreshComparison() {
  try {
    const response = await fetch(matchedOrigin + '/api/matched-comparison', {
      cache: 'no-store', signal: AbortSignal.timeout(5500)
    });
    if (!response.ok) throw Error(response.status);
    const data = await response.json();
    if (data.scope !== 'equal_attempts') throw Error('Unexpected comparison scope');
    if (!data.rows.length) return;
    state.matched = data;
    renderGates();
    renderComparison();
    renderFollowup();
    if ($('mining-model').value === 'random') {
      windowOptions();
      renderMining();
      await loadFactors();
    }
  } catch {
    $('comparison-status').textContent = state.matched ? '配对数据读取延迟 · 保留上次结果' : '等待配对数据连接';
  }
}

function renderFollowup() {
  const data = state.matched;
  if (!data?.rows.length) return;
  const selected = Number($('followup-period').value);
  const pool = $('comparison-pool').value;
  const table = $('followup-rows');
  $('followup-status').textContent = pools[pool] + ' · 三组各 ' + fmt(data.paired_batches)
    + ' 批配对搜索 · 行情截至 ' + data.latest_data;
  const revision = [data.updated, pool, selected].join('|');
  if (table.dataset.revision === revision) return;
  table.dataset.revision = revision;
  const statusCell = (period, arm, first, attempts) => {
    const item = period.counts?.[arm];
    if (!item) return el('td', '待成熟');
    const cell = el('td', countAndYield(item.passed, attempts));
    cell.title = '本窗口首检达标 ' + fmt(first) + ' 个 · 连续达标 ' + fmt(item.continuous) + ' 个';
    return cell;
  };
  table.replaceChildren(...data.rows.filter(item => item.pool === pool).map(item => {
    const tr = el('tr');
    const title = el('th', item.window);
    title.scope = 'row';
    const period = item.periods[selected];
    const dates = el('td');
    const inner = el('div', null, 'follow-cell');
    inner.append(el('span', period.start ? period.start + ' 至 ' + (period.end || '待到期') : '尚未开始'));
    inner.append(el('small', period.mature ? '最后标签 ' + period.label_end : '已成熟 ' + period.label_ready_days + ' / 20 日'));
    inner.append(el('small', '首检 ' + item.first_start + ' 至 ' + item.first_end));
    dates.append(inner);
    const csv = el('td', '—');
    if (item.details) {
      const link = el('a', '指标明细 CSV');
      link.href = matchedOrigin + item.details;
      csv.replaceChildren(link);
    }
    tr.append(title, dates, el('td', fmt(item.attempts)),
      ...Object.keys(matchedModels).map(arm => statusCell(period, arm, item.first[arm], item.attempts)), csv);
    return tr;
  }));
}

async function refreshCurrentValidation() {
  try {
    const response = await fetch(validationOrigin + '/api/current-validation', {
      cache: 'no-store', signal: AbortSignal.timeout(5500)
    });
    if (!response.ok) throw Error(response.status);
    const data = await response.json();
    if (data.scope !== 'full' || !data.gates) return;
    state.current = data;
    const arm = miningArm();
    if (arm) renderMiningTotals(arm);
    renderGates();
  } catch {
    if (!state.current) $('current-model-results').textContent = '等待全量挖掘记录';
  }
}
async function refresh() {
  try {
    const response = await fetch('/api/status', {cache: 'no-store', signal: AbortSignal.timeout(5500)});
    if (!response.ok) throw Error(response.status);
    state.data = await response.json();
    $('fresh').textContent = '实时 · ' + clock(state.data.updated);
    $('live-dot').classList.add('ready');
    renderComparisonLive();
    renderLiveWindows();
    renderTraining();
    windowOptions();
    renderMining();
    await loadFactors();
  } catch {
    $('fresh').textContent = state.data ? '读取延迟 · ' + clock(state.data.updated) : '等待连接';
    $('live-dot').classList.remove('ready');
    renderComparisonLive(true);
    renderLiveWindows(true);
  }
}

$('train-metric').addEventListener('change', renderTraining);
$('live-model').addEventListener('change', () => renderLiveWindows());
$('live-pool').addEventListener('change', () => renderLiveWindows());
$('comparison-pool').addEventListener('change', () => { renderComparison(); renderFollowup(); });
$('comparison-stages').addEventListener('change', renderComparison);
$('followup-period').addEventListener('change', renderFollowup);
$('mining-model').addEventListener('change', () => { windowOptions(); resetFactors(); });
$('pool').addEventListener('change', () => { windowOptions(); resetFactors(); });
$('windows').addEventListener('change', resetFactors);
let searchTimer;
$('search').addEventListener('input', () => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(resetFactors, 220);
});
$('previous').addEventListener('click', () => { if (state.page > 1) { state.page--; loadFactors(); } });
$('next').addEventListener('click', () => { if (state.page < state.pageCount) { state.page++; loadFactors(); } });

let pollTimer;
let pollingInProgress = false;
async function polling() {
  if (pollingInProgress) return;
  clearTimeout(pollTimer);
  pollingInProgress = true;
  try {
    await Promise.allSettled([refresh(), refreshComparison(), refreshCurrentValidation()]);
  } finally {
    pollingInProgress = false;
    pollTimer = setTimeout(polling, pollDelay);
  }
}
document.addEventListener('visibilitychange', () => { if (!document.hidden) polling(); });
polling();
