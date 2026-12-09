const $ = (id) => document.getElementById(id);
let activeHours = 168;

function formatTime(value, options = { month: 'short', day: 'numeric', hour: 'numeric' }) {
  return new Intl.DateTimeFormat('en-IN', options).format(new Date(value));
}

function categoryClass(category) {
  return (category || 'unknown').toLowerCase().replaceAll(' ', '-');
}

function drawChart(items) {
  const svg = $('aqi-chart');
  const points = items.filter((item) => item.aqi !== null);
  if (!points.length) {
    svg.innerHTML = '<text x="30" y="130" fill="#91a19a" font-size="12">No AQI readings for this time window</text>';
    return;
  }
  const W = 900, H = 260, left = 7, right = 5, top = 9, bottom = 11;
  const maxValue = Math.max(100, Math.ceil(Math.max(...points.map((p) => p.aqi)) / 50) * 50);
  const minValue = 0;
  const x = (i) => left + i * (W - left - right) / Math.max(points.length - 1, 1);
  const y = (value) => top + (maxValue - value) * (H - top - bottom) / (maxValue - minValue);
  const line = points.map((p, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(p.aqi).toFixed(1)}`).join(' ');
  const area = `${line} L${x(points.length - 1)},${H - bottom} L${x(0)},${H - bottom} Z`;
  const grid = [0, .25, .5, .75, 1].map((fraction) => {
    const gy = top + fraction * (H - top - bottom);
    return `<line class="chart-grid" x1="0" y1="${gy}" x2="${W}" y2="${gy}"/>`;
  }).join('');
  const last = points[points.length - 1];
  svg.innerHTML = `<defs><linearGradient id="areaFill" x1="0" x2="0" y1="0" y2="1"><stop offset="0%" stop-color="#70ad87" stop-opacity=".24"/><stop offset="100%" stop-color="#70ad87" stop-opacity=".015"/></linearGradient></defs>${grid}<path class="chart-area" d="${area}"/><path class="chart-line" d="${line}"/><circle class="chart-point" cx="${x(points.length - 1)}" cy="${y(last.aqi)}" r="4"/>`;
  const labels = [maxValue, Math.round(maxValue * .75), Math.round(maxValue * .5), Math.round(maxValue * .25), 0];
  $('y-labels').innerHTML = labels.map((n) => `<span>${n}</span>`).join('');
  const firstTime = points[0].timestamp, midTime = points[Math.floor(points.length / 2)].timestamp, lastTime = last.timestamp;
  $('x-labels').innerHTML = [firstTime, midTime, lastTime].map((t) => `<span>${formatTime(t, { month: 'short', day: 'numeric', hour: 'numeric' })}</span>`).join('');
}

function renderPollutants(items) {
  const latest = [...items].reverse().find((item) => item.aqi !== null && item.pollutants);
  if (!latest) return;
  const values = Object.entries(latest.pollutants).filter(([, value]) => value !== null);
  const max = Math.max(...values.map(([, value]) => value), 1);
  $('pollutants').innerHTML = values.map(([name, value]) => `<div class="pollutant-row"><span class="pollutant-name">${name}</span><span class="pollutant-track"><i style="width:${Math.max(4, value / max * 100)}%"></i></span><span class="pollutant-val">${Number(value).toLocaleString('en-IN')}</span></div>`).join('');
}

async function loadDashboard() {
  try {
    const [summaryResponse, forecastResponse, historyResponse, metricsResponse] = await Promise.all([
      fetch('/api/summary'), fetch('/api/predict/next-hour'),
      fetch(`/api/history?hours=${activeHours}`), fetch('/api/metrics')
    ]);
    for (const response of [summaryResponse, forecastResponse, historyResponse, metricsResponse]) {
      if (!response.ok) throw new Error(`API returned ${response.status}`);
    }
    const [summary, forecast, history, metrics] = await Promise.all([
      summaryResponse.json(), forecastResponse.json(), historyResponse.json(), metricsResponse.json()
    ]);

    $('date-window').textContent = `${formatTime(summary.period_start, { month: 'short', day: 'numeric' })} – ${formatTime(summary.period_end, { month: 'short', day: 'numeric', year: 'numeric' })}`;
    $('latest-aqi').textContent = Math.round(summary.latest_measured_aqi);
    $('latest-category').textContent = summary.latest_category;
    $('latest-category').className = `aqi-category ${categoryClass(summary.latest_category)}`;
    $('latest-time').textContent = formatTime(summary.latest_measured_at);
    $('forecast-aqi').textContent = Math.round(forecast.predicted_aqi);
    $('forecast-category').textContent = forecast.category;
    $('forecast-category').className = `aqi-category ${categoryClass(forecast.category)}`;
    $('forecast-time').textContent = formatTime(forecast.forecast_for, { month: 'short', day: 'numeric', hour: 'numeric' });
    $('coverage').innerHTML = `${summary.hourly_rows}<small> hours</small>`;
    $('valid-count').textContent = summary.hours_with_aqi;
    $('coverage-fill').style.width = `${summary.hours_with_aqi / summary.hourly_rows * 100}%`;
    drawChart(history.items);
    renderPollutants(history.items);
    const ridge = metrics.holdout_metrics['Ridge regression'];
    const baseline = metrics.holdout_metrics['Persistence baseline'];
    $('ridge-mae').textContent = ridge.MAE.toFixed(2);
    $('baseline-mae').textContent = baseline.MAE.toFixed(2);
    $('model-insight').textContent = ridge.MAE < baseline.MAE
      ? 'Ridge regression beats the persistence baseline on this time-ordered holdout.'
      : `The persistence baseline is more accurate on this holdout (MAE ${baseline.MAE.toFixed(2)} vs ${ridge.MAE.toFixed(2)}). More months of data are needed.`;
  } catch (error) {
    $('model-insight').textContent = `Could not load dashboard data: ${error.message}. Check that the FastAPI server is running.`;
    $('latest-category').textContent = 'API unavailable';
  }
}

document.querySelectorAll('.range-btn').forEach((button) => {
  button.addEventListener('click', () => {
    document.querySelector('.range-btn.selected')?.classList.remove('selected');
    button.classList.add('selected');
    activeHours = Number(button.dataset.hours);
    loadDashboard();
  });
});
$('refresh').addEventListener('click', loadDashboard);
loadDashboard();
