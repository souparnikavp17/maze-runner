const $ = selector => document.querySelector(selector);
const seek = $('#seek'), play = $('#play');
const end = Math.max(run.before.length, run.after.length) - 1;
seek.max = seek.value = end;
let timer;
const xy = i => [i % 5 * 60 + 30, Math.floor(i / 5) * 60 + 30];
const tiles = run.grid.map((wall,i) => {
  const [x,y] = xy(i);
  return `<rect x="${x-28}" y="${y-28}" width="56" height="56" rx="7" fill="${wall?'#080b12':'#30394d'}"/>`;
}).join('');

function board(frames, title, color) {
  const n = Math.min(+seek.value, frames.length - 1);
  const [pos, reward] = frames[n];
  const [x,y] = xy(pos);
  const path = frames.slice(0,n+1).map(([i]) => xy(i)).join(' ');
  const status = pos === run.goal ? 'Solved' : n === frames.length-1 ? 'Timed out' :
    n && frames[n-1][0] === pos ? 'Blocked' : n ? 'Moving' : 'Start';
  return `<article><div class="row"><h2>${title}</h2><b>${status}</b></div>
    <svg viewBox="0 0 300 300" role="img" aria-label="${title} path, row ${Math.floor(pos/5)+1}, column ${pos%5+1}">
    ${tiles}<polyline points="${path}" stroke="${color}" fill="none" stroke-width="6" stroke-linejoin="round"/>
    <circle cx="30" cy="30" r="7" fill="${color}"/>
    <circle cx="${x}" cy="${y}" r="17" fill="${color}" stroke="#10131b" stroke-width="3"/>
    <text x="270" y="280" font-size="30" text-anchor="middle" fill="#ffdc60" stroke="#543c00">★</text></svg>
    <div class="row"><output>${n} moves</output><output>Reward ${reward}</output></div></article>`;
}
function draw() {
  $('section').innerHTML = board(run.before,'Before · Random','#fbb88e') +
    board(run.after,'After · Trained','#9bf3cd');
  $('#count').textContent = `Move ${seek.value} / ${end}`;
}
function pause() {
  clearInterval(timer);
  timer = null;
  play.textContent = +seek.value === end ? '▶ Replay' : '▶ Play';
}
function advance() {
  seek.value = (+seek.value + 1) % (end + 1);
  if (+seek.value === end) pause();
  draw();
}
function start() {
  if (+seek.value === end) advance();
  play.textContent = 'Ⅱ Pause';
  timer = setInterval(advance, 330 / +$('#speed').value);
}
play.onclick = () => timer ? pause() : start();
$('#step').onclick = () => { pause(); advance(); pause(); };
seek.oninput = () => { pause(); draw(); };
$('#speed').onchange = () => { if (timer) { pause(); start(); } };
draw();

for (const [key, label] of [['rewards','Reward'],['steps','Moves'],['success','Success rate']]) {
  const values = run.curves[key];
  const low = Math.min(...values), high = Math.max(...values);
  const format = v => key === 'success' ? Math.round(v*100)+'%' : v.toFixed(1);
  const points = values.map((v,i) => [4+232*i/(values.length-1), 76-70*(v-low)/(high-low||1)]).join(' ');
  $('#charts').innerHTML += `<article>${label}<p>${format(values[0])} → ${format(values.at(-1))}</p>
    <svg viewBox="0 0 240 84"><path d="M4 41H236" stroke="#495268" stroke-dasharray="4"/>
    <polyline points="${points}" fill="none" stroke="#9bf3cd" stroke-width="3"/></svg>
    <div class="row"><output>1–50</output><output>1951–2000</output></div></article>`;
}
