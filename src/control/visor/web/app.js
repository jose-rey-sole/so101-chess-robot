"use strict";
const $ = s => document.querySelector(s);
const $$ = s => [...document.querySelectorAll(s)];
const esc = v => String(v ?? "").replace(/[&<>"']/g, c => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
}[c]));
const tinta = "#22302A", verde = "#1F8A4C", rojo = "#C8102E", oscuro = "#E5852F", claro = "#B9DC9B";
const nombresPiezas = {q: "Dama", r: "Torre", b: "Alfil", n: "Caballo"};
const valoresPiezas = {p: 1, n: 3, b: 3, r: 5, q: 9};
const ficheroPieza = (t, c) => /^[pnbrqk]$/.test(t) ? `/piezas/${c === "b" ? "b" : "w"}${t.toUpperCase()}.svg` : "";
const imgPieza = (t, c, alt = "") => ficheroPieza(t, c) ?
  `<img class="pieza-icono" src="${ficheroPieza(t, c)}" alt="${esc(alt)}">` : "";
let S, vista = "partida", sel, dialogo, promocionLocal, finVisto, inicioLocal = false;
let enviando = false, consulta = false, modoInicio = "stockfish", configFormulario;
let bloqueo = null, avisoAccion = "", cache = {};
let ultimaFilaHistorial = null;

function set(id, html) {
  if (cache[id] !== html) { cache[id] = html; $(id).innerHTML = html; }
}
function fit() {
  const k = Math.min(innerWidth / 1920, innerHeight / 1080);
  const app = $("#app");
  app.style.transform = `scale(${k})`;
  app.style.left = (innerWidth - 1920 * k) / 2 + "px";
  app.style.top = (innerHeight - 1080 * k) / 2 + "px";
}
addEventListener("resize", fit);
fit();

async function post(accion, extra = {}) {
  if (enviando) return false;
  enviando = true;
  avisoAccion = "";
  try {
    const datos = {accion, partida: S?.partida, n: S?.sans.length, fase_id: S?.fase_id, ...extra};
    const r = await fetch("/api/accion", {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(datos)
    });
    const resultado = await r.json();
    if (!resultado.ok) avisoAccion = resultado.error || "La acción ya no está disponible.";
    else if (resultado.id) bloqueo = {id: resultado.id, partida: datos.partida};
    return resultado.ok;
  } catch {
    avisoAccion = "No se pudo enviar la acción al visor.";
    return false;
  } finally {
    enviando = false;
  }
}

function ir(v) {
  vista = v;
  $$(".view").forEach(e => e.classList.toggle("on", e.id === "v-" + v));
  $$(".tab").forEach(e => e.classList.toggle("on", e.dataset.v === v));
}
$$("[data-v]").forEach(b => b.onclick = () => ir(b.dataset.v));

function piezas(fen) {
  const out = [];
  fen.split(" ")[0].split("/").forEach((fila, i) => {
    let f = 0;
    for (const ch of fila) {
      if (/\d/.test(ch)) f += +ch;
      else out.push({t: ch.toLowerCase(), c: ch === ch.toUpperCase() ? "w" : "b", f: f++, r: 7-i});
    }
  });
  return out;
}
const sq = (f, r) => "abcdefgh"[f] + (r+1);
const punto = s => ["abcdefgh".indexOf(s[0]) * 100 + 50, (8 - Number(s[1])) * 100 + 50];
const destinos = () => [...new Set((S.legales || []).filter(u => u.startsWith(sel || "!")).map(u => u.slice(2, 4)))];
const modoDos = () => S.modo_partida === "dos";
const turnoSimBlanco = () => S.modo === "simulado" && S.fase === "turno_humano";
const turnoOperador = () => S.fase === "turno_operador";
const bloqueado = () => Boolean(enviando || bloqueo || S.orden_pendiente);

function flecha(plan, color = "#1565C0", ancho = 22, clase = "flecha") {
  const [x0, y0] = punto(plan.desde), [x1, y1] = punto(plan.hasta);
  const dx = x1 - x0, dy = y1 - y0;
  const caballo = (plan.pieza === "n" || plan.san?.startsWith("N")) && Math.abs(dx * dy) === 20000;
  const quiebre = caballo ? (Math.abs(dx) > Math.abs(dy) ? [x1, y0] : [x0, y1]) : null;
  const [qx,qy] = quiebre || [x0,y0];
  const [tx,ty] = quiebre || [x1,y1];
  const largo = Math.hypot(x1-qx,y1-qy), inicio = Math.hypot(tx-x0,ty-y0);
  if (!largo || !inicio) return "";
  const punta=54*Math.sqrt(ancho/22), ala=18*Math.sqrt(ancho/22);
  const ux=(x1-qx)/largo, uy=(y1-qy)/largo, bx=x1-punta*ux, by=y1-punta*uy;
  return `<g class="${clase}" fill="${color}"><path d="M ${x0+36*(tx-x0)/inicio} ${y0+36*(ty-y0)/inicio} ${quiebre ? `L ${qx} ${qy}` : ""} L ${bx+ux} ${by+uy}" fill="none" stroke="${color}" stroke-width="${ancho}"/><polygon points="${x1},${y1} ${bx-ala*uy},${by+ala*ux} ${bx+ala*uy},${by-ala*ux}"/></g>`;
}
// flechas de jaque: mientras el brazo mueve o se revisa el tablero no se dibujan las salidas
function vistaJaque() {
  const v = S.vias_jaque;
  if (!v) return null;
  const ocupado = ["moviendo", "verificando", "gesto"].includes(S.fase);
  return {ataques: v.ataques, salidas: ocupado || S.fase === "fin" ? [] : v.salidas};
}

function boardSvg() {
  const partes = [`<rect width="800" height="800" fill="${oscuro}"/>`];
  for(let r=0;r<8;r++) for(let f=0;f<8;f++) {
    if ((f+r)%2) partes.push(`<rect x="${f*100}" y="${(7-r)*100}" width="100" height="100" fill="${claro}"/>`);
  }
  const resaltadas = new Set([sel, S.ultima?.desde, S.ultima?.hasta, S.plan?.desde, S.plan?.hasta,
    S.pendiente?.desde, S.pendiente?.hasta].filter(Boolean));
  for(const s of resaltadas) {
    const [x,y] = punto(s);
    partes.push(`<rect x="${x-50}" y="${y-50}" width="100" height="100" fill="#FFF23D" opacity=".55"/>`);
  }
  for(let i=0;i<8;i++) {
    partes.push(`<text x="6" y="${(7-i)*100+21}" font-size="18" font-weight="600" fill="${tinta}">${i+1}</text>`);
    partes.push(`<text x="${i*100+94}" y="793" font-size="18" font-weight="600" text-anchor="end" fill="${tinta}">${"abcdefgh"[i]}</text>`);
  }
  for(const s of destinos()) {
    const [x,y] = punto(s);
    partes.push(`<circle cx="${x}" cy="${y}" r="12" fill="${tinta}" opacity=".52"/>`);
  }
  for(const p of piezas(S.fen)) {
    partes.push(`<image x="${p.f*100+8}" y="${(7-p.r)*100+8}" width="84" height="84" href="${ficheroPieza(p.t,p.c)}" pointer-events="none"/>`);
  }
  const jaque = vistaJaque();
  if (jaque) {
    for (const a of jaque.ataques) partes.push(flecha(a, "#D50000", 18, "flecha-jaque"));
    for (const m of jaque.salidas) partes.push(flecha(m, "#00A152", 14, "flecha-salida"));
  }
  if (S.plan && S.fase !== "verificando" && S.fase !== "fin") partes.push(flecha(S.plan));
  return `<svg viewBox="0 0 800 800" id="bsvg" role="img" aria-label="Tablero de ajedrez">${partes.join("")}</svg>`;
}

$("#board").addEventListener("click", async e => {
  if (!S || bloqueado() || !(turnoOperador() || turnoSimBlanco())) return;
  const r = $("#bsvg").getBoundingClientRect();
  const f = Math.floor((e.clientX-r.left)/r.width*8), rank = 7-Math.floor((e.clientY-r.top)/r.height*8);
  if (f<0 || f>7 || rank<0 || rank>7) return;
  const s = sq(f,rank), c = turnoOperador() ? "b" : "w";
  const opciones = (S.legales || []).filter(u => u.startsWith((sel || "!") + s));
  if (opciones.length) {
    const d = sel; sel = null;
    if (opciones.some(u => u.length === 5)) promocionLocal = {desde: d, hasta: s, c};
    else await enviarJugada(opciones[0], c);
  } else {
    const p = piezas(S.fen).find(p => sq(p.f,p.r) === s);
    sel = s !== sel && p?.c === c ? s : null;
  }
  render();
  tick();
});
const enviarJugada = (uci, c) => c === "b" ? post("jugada", {uci}) : post("preview", {uci});
// ---------- gemelo digital (seudo-3D desde el FEN) ----------
const F=840,ZF=20,ZN=12,YH=-130,C=9000,CX=310, n1=v=>v.toFixed(1);
const pr=(X,Y,Z)=>[CX+X*F/Z,YH+(C-F*Y)/Z];
const poly=(pts,fill,ex="")=>`<polygon points="${pts.map(p=>n1(p[0])+","+n1(p[1])).join(" ")}" fill="${fill}" ${ex}/>`;
const DEFS=`<defs><g id="pp"><ellipse rx=".3" ry=".12"/><path d="M-.19 0L-.09 -.42H.09L.19 0Z"/><circle cy="-.56" r=".14"/></g><g id="pr"><ellipse rx=".32" ry=".12"/><path d="M-.22 0L-.17 -.68H.17L.22 0Z"/><rect x="-.23" y="-.88" width=".46" height=".2"/></g><g id="pn"><ellipse rx=".32" ry=".12"/><path d="M-.2 0L-.12 -.5L-.22 -.72L-.02 -.95L.2 -.78L.13 -.5L.2 0Z"/></g><g id="pb"><ellipse rx=".32" ry=".12"/><path d="M-.2 0L-.07 -.66H.07L.2 0Z"/><ellipse cy="-.8" rx=".12" ry=".17"/><circle cy="-1.02" r=".05"/></g><g id="pq"><ellipse rx=".34" ry=".12"/><path d="M-.24 0L-.1 -.78H.1L.24 0Z"/><circle cy="-.94" r=".17"/><circle cy="-1.18" r=".06"/></g><g id="pk"><ellipse rx=".34" ry=".12"/><path d="M-.24 0L-.1 -.82H.1L.24 0Z"/><circle cy="-.98" r=".15"/><path d="M-.03 -1.4H.03V-1.12H-.03ZM-.1 -1.3H.1V-1.24H-.1Z"/></g></defs>`;
function twinSvg(){
  const t=[poly([pr(-4,0,ZF),pr(4,0,ZF),pr(4,0,ZN),pr(-4,0,ZN)],"#B9DC9B")];
  for(let v=0;v<8;v++)for(let f=0;f<8;f++) if((f+(7-v))%2===0){const Z0=ZF-v,Z1=ZF-v-1;t.push(poly([pr(f-4,0,Z0),pr(f-3,0,Z0),pr(f-3,0,Z1),pr(f-4,0,Z1)],"#E5852F"));}
  const [x0,y0]=pr(-4,0,ZN),[x1]=pr(4,0,ZN);t.push(`<path d="M${n1(x0)} ${n1(y0)}H${n1(x1)}V${n1(y0+16)}H${n1(x0)}Z" fill="#8C7358"/>`);
  const cuad=(s,fill,ex)=>{const f="abcdefgh".indexOf(s[0]),v=8-+s[1];t.push(poly([pr(f-4,0,ZF-v),pr(f-3,0,ZF-v),pr(f-3,0,ZF-v-1),pr(f-4,0,ZF-v-1)],fill,ex));};
  if(S.plan){cuad(S.plan.desde,"#C8102E",'opacity=".55"');cuad(S.plan.hasta,"none",'stroke="#C8102E" stroke-width="2.5" stroke-dasharray="5 4"');}
  const ps=piezas(S.fen).sort((a,b)=>a.r-b.r);
  for(const p of ps){const Z=ZF-(7-p.r)-0.5;const [sx,sy]=pr(p.f+.5-4,0,Z);const w=p.c==="w";
    t.push(`<use href="#p${p.t}" transform="translate(${n1(sx)} ${n1(sy)}) scale(${n1(F/Z)})" fill="${w?"#F4F1E8":"#23202C"}" stroke="${w?"#2A2A2A":"#EDE9F7"}" stroke-width=".035"/>`);}
  // brazo (esquemático desde las juntas simuladas)
  const reposo=[-95,-60,60,20,0,0],q=S.tele.q.map((v,i)=>v??reposo[i]);const a1=(q[1]+100)/200,a2=(q[2]-60)/80,gx=(q[0]/60);
  const J=[pr(0,0,21.6),pr(0,2.6,21.6),pr(-1.8+gx*3+a1,4.0,20.8-a2),pr(-.5+gx*3,2.4+a1,18.6-a2*2),pr(-.5+gx*3,1.5,18.5-a2*2)];
  const pts=J.slice(1).map(p=>n1(p[0])+","+n1(p[1])).join(" ");
  t.push(`<ellipse cx="${n1(J[0][0])}" cy="${n1(J[0][1])}" rx="36" ry="12" fill="#2B3340"/>`);
  for(const [w,c] of [[19,"#651D27"],[12,"#C8102E"]])t.push(`<polyline points="${n1(J[0][0])},${n1(J[0][1])} ${pts}" fill="none" stroke="${c}" stroke-width="${w}" stroke-linecap="round" stroke-linejoin="round"/>`);
  for(const p of J.slice(1,4))t.push(`<circle cx="${n1(p[0])}" cy="${n1(p[1])}" r="10" fill="#181E27" stroke="#F4C7C5" stroke-width="3"/>`);
  const g=J[4],ap=(S.tele.grip_mm??40)/70*10;t.push(`<path d="M${n1(g[0]-ap)} ${n1(g[1]-2)}V${n1(g[1]+24)}M${n1(g[0]+ap)} ${n1(g[1]-2)}V${n1(g[1]+24)}" stroke="#D5DBE6" stroke-width="5" stroke-linecap="round"/>`);
  return `<svg viewBox="0 0 620 704" preserveAspectRatio="xMidYMid meet">${DEFS}<rect width="620" height="704" fill="#E6D6BA"/>${t.join("")}</svg>`;
}
// ---------- cámaras (en simulación son figuras; en real serán <img> de los streams) ----------
function camFija(){const cw=26,ch=22,ox=47,oy=8;const c=['<rect width="302" height="192" fill="#E6D6BA"/>'];
  for(let f=0;f<8;f++)for(let r=0;r<8;r++)c.push(`<rect x="${ox+f*cw}" y="${oy+(7-r)*ch}" width="${cw}" height="${ch}" fill="${(f+r)%2===0?"#E5852F":"#B9DC9B"}"/>`);
  for(const p of piezas(S.fen))c.push(`<circle cx="${ox+p.f*cw+13}" cy="${oy+(7-p.r)*ch+11}" r="7" fill="${p.c==="w"?"#F4F1E8":"#23202C"}" stroke="${p.c==="w"?"#2A2A2A":"#EDE9F7"}" stroke-width="1.2"/>`);
  return `<svg viewBox="0 0 302 192">${c.join("")}<text x="8" y="186" font-size="10" fill="#22302A">Simulado</text></svg>`;}
const camMuneca=()=>`<svg viewBox="0 0 302 192"><rect width="302" height="192" fill="#B9DC9B"/><polygon points="0,86 112,86 96,142 0,142" fill="#E5852F"/><polygon points="190,86 302,86 302,142 206,142" fill="#E5852F"/><polygon points="127,160 139,112 163,112 175,160" fill="#23202C"/><circle cx="151" cy="91" r="20" fill="#23202C"/><rect x="76" y="84" width="26" height="76" rx="4" fill="#E5484D"/><rect x="200" y="84" width="26" height="76" rx="4" fill="#E5484D"/><text x="8" y="186" font-size="10" fill="#333">Simulado</text></svg>`;

const camReal=c=>`<img class="vivo" data-cam="${c}" src="/cam/${c}" alt="sin señal de cámara">`;
const refrescar=sel_=>$$(sel_).forEach(i=>{if(i.complete)i.src=`/cam/${i.dataset.cam}?t=${Date.now()}`;});
setInterval(()=>refrescar('img.vivo:not([data-cam="gemelo"])'),500);setInterval(()=>refrescar('img.vivo[data-cam="gemelo"]'),120);


function avatar(nombre, color, robot = false) {
  const inicial = [...String(nombre || "").trim()][0]?.toUpperCase() || "J";
  return robot ? '<span class="avatar"><img src="/cherry_bot.svg" alt=""></span>' :
    `<span class="avatar persona ${color === "w" ? "blancas" : "negras"}">${esc(inicial)}</span>`;
}
function capturadas(tipos, rivales, color) {
  const valor = piezas => piezas.reduce((n,t) => n + (valoresPiezas[t] || 0), 0);
  const ventaja = valor(tipos) - valor(rivales);
  const grupos = Object.keys(valoresPiezas).map(t => {
    const n = tipos.filter(p => p === t).length;
    return n ? `<span class="grupo">${imgPieza(t,color).repeat(n)}</span>` : "";
  }).join("");
  return `<span class="capturadas" aria-label="Piezas capturadas">${grupos}${ventaja > 0 ? `<span class="ventaja">+${ventaja}</span>` : ""}</span>`;
}
function jugador(nombre, color, t, rival, robot = false) {
  const etiqueta = color === "b" ? "Negras" : "Blancas";
  const nivel = robot ? (S.modo === "real" ? ` · ELO ${S.elo_juego ?? S.elo}` : ` · nivel ${S.nivel}`) : "";
  return `<div class="pl ${S.turno===color && S.fase!=="fin" ? "turno" : ""}">${avatar(nombre,color,robot)}
    <div class="info"><div class="linea">${esc(nombre)} <span class="tag">${etiqueta}${robot ? " · robot" : ""}${nivel}</span></div>
    ${capturadas(t,rival,color === "b" ? "w" : "b")}</div></div>`;
}
function progreso() {
  const i = S.tele.paso_brazo;
  if (!Number.isInteger(i) || i < 0 || !S.tele.activo || S.fase !== "moviendo") return "";
  const nombre = S.movimientos_brazo > 1 ? `Movimiento ${S.movimiento_brazo} de ${S.movimientos_brazo}` : "Progreso del brazo";
  return `<div class="avance-title">${nombre}</div><div class="barra">${["Ir","Agarrar","Trasladar","Soltar","Volver"].map((t,j) =>
    `<span class="${i===j ? "ahora" : i>j ? "hecho" : ""}">${t}</span>`).join("")}</div>`;
}
function render() {
  if (!S) return;
  if (bloqueo && (S.partida !== bloqueo.partida || S.orden_ack === bloqueo.id ||
      (!S.orden_pendiente && performance.now() > (bloqueo.fin ??= performance.now()+3500)))) bloqueo = null;
  if (!(turnoOperador() || turnoSimBlanco())) sel = null;
  $("#badge").textContent = S.modo === "simulado" ? "Simulado" : "En vivo";
  $("#conn").textContent = `Jugada ${Math.floor(S.sans.length/2)+1}`;
  const cap = S.capturas;
  set("#pl-robot", jugador(S.robot, "b", cap.blancas, cap.negras, !modoDos()));
  set("#pl-human", jugador(S.humano, "w", cap.negras, cap.blancas));
  set("#board", boardSvg());
  set("#twin", S.gemelo ? camReal("gemelo") : twinSvg());
  set("#camf", S.modo === "real" ? camReal("fija") : camFija());
  set("#camw", S.modo === "real" ? camReal("muneca") : camMuneca());
  const pasos = S.pasos.map(p => `<li class="${p.e}">${esc(p.t)}</li>`).join("");
  const aviso = avisoAccion || S.aviso;
  const marcada = S.pendiente && turnoSimBlanco() ? `<p>Jugada marcada <b>${esc(S.pendiente.san)}</b></p>` : "";
  const j = vistaJaque();
  const leyenda = j && j.salidas.length ? `<div class="leyenda-jaque"><b>¡Jaque!</b> <span class="rojo">Rojo</span>: quién ataca.
    <span class="verde">Verde</span>: ${j.salidas.length === 1 ? "la única salida" : `las ${j.salidas.length} salidas`} (${j.salidas.map(m => `${m.desde}→${m.hasta}`).map(esc).join(", ")}).</div>` : "";
  set("#estado", `<span class="lbl">Estado</span><h2>${esc(S.titulo || "Preparación")}</h2><ol>${pasos}</ol>
    ${leyenda}${marcada}${aviso ? `<div class="aviso${aviso.startsWith("Jugada inválida") ? " invalida" : ""}" role="status">${esc(aviso)}</div>` : ""}${progreso()}`);
  const filas = S.jugadas.slice().reverse().map((j,i) => `<tr class="${i === 0 ? "last" : ""}">
    <td>${j.n}</td><td>${esc(j.blanca)}</td><td>${esc(j.negra)}</td></tr>`).join("");
  set("#jug",`<span class="lbl">Jugadas</span><table><thead><tr><th>#</th><th>Blancas</th><th>Negras</th></tr></thead>
    <tbody>${filas || '<tr><td colspan="3" class="muted">Aún sin jugadas</td></tr>'}</tbody></table>`);
  set("#nivel-partida", modoDos() ? "Modo · Dos personas" : S.modo === "real" ?
      `ELO de Cherry_Bot · <b>${S.elo_juego ?? S.elo}</b>` : `Nivel de Cherry_Bot · <b>${S.nivel}</b>`);
  const permitido = S.modo !== "real" || S.canal;
  const ocupado = bloqueado() || S.tele.activo || ["leyendo","pensando","moviendo","verificando","gesto","instalando"].includes(S.fase);
  set("#botones", `${S.modo === "simulado" ? `<button class="btn full" id="b-listo" ${turnoSimBlanco() && S.pendiente && !ocupado ? "" : "disabled"}>Listo · ya jugué</button>` : ""}
    ${permitido ? `<button class="btn full" id="b-nueva" ${ocupado ? "disabled" : ""}>Nueva partida</button>
    <button class="btn danger" id="b-rend" ${ocupado || !["turno_humano","turno_operador"].includes(S.fase) ? "disabled" : ""}>Rendirse</button>` : ""}`);
  if (vista === "tecnico") tecnico();
  else if (vista === "motores") motores();
  else if (vista === "historial") historial();
  if (S.pedir_config || inicioLocal || (S.modo === "simulado" && S.fase === "inicio")) {
    prepararInicio();
    if (vista === "partida") ir("nueva");
  } else if (vista === "nueva") ir("partida");
  modal();
}

$("#botones").addEventListener("click", async e => {
  const id = e.target.id;
  if (id === "b-listo") await post("listo");
  if (id === "b-rend") dialogo = "rendirse";
  if (id === "b-nueva") {
    if (S.modo === "simulado" && ["fin","inicio"].includes(S.fase)) abrirInicio();
    else dialogo = "nueva";
  }
  render(); tick();
});

function abrirInicio() { inicioLocal = true; configFormulario = null; prepararInicio(); ir("nueva"); }
function prepararInicio() {
  const id = S.partida || S.modo;
  if (configFormulario !== id) {
    configFormulario = id;
    modoInicio = modoDos() ? "dos" : "stockfish";
    $("#nombre").value = S.humano === "Jugador" ? "" : S.humano;
    $("#nombre2").value = modoDos() ? S.robot : "";
    const i = $("#nivel2");
    [i.min, i.max, i.step, i.value] = S.modo === "real" ?
      [S.elo_min, S.elo_max, 50, S.elo] : [1,20,1,S.nivel];
  }
  mostrarModo();
  $("#inicio-aviso").textContent = avisoAccion || S.aviso || "";
}
function mostrarModo() {
  const dos = modoInicio === "dos";
  $("#inicio-titulo").textContent = dos ? "Jueguen en el tablero" : "¿Le ganas a Cherry_Bot?";
  $("#inicio-descripcion").textContent = dos ? "Una persona mueve las piezas y la otra usa el brazo robótico." :
    "Un brazo robótico que juega ajedrez contra ti.";
  $("#nombre-label").textContent = dos ? "Jugador del tablero (blancas)" : "Tu nombre";
  $("#campo-nivel").hidden = dos;
  $("#campo-nombre2").hidden = !dos;
  $("#inicio-blancas").textContent = `${$("#nombre").value.trim() || (dos ? "Jugador del tablero" : "Tú")} juegas con blancas.`;
  $("#inicio-negras").textContent = `${dos ? $("#nombre2").value.trim() || "Jugador de la pantalla" : "Cherry_Bot"} juega con negras.`;
  $("#nivel-label").textContent = S.modo === "real" ? "Nivel del robot (ELO)" : "Nivel de Cherry_Bot";
  $("#nivv2").textContent = $("#nivel2").value;
  $("#empezar").textContent = S.modo === "real" && !S.canal ? "Guardar y ver la partida" : "Empezar partida";
  $("#empezar").disabled = bloqueado();
  $$("[data-modo]").forEach(b => {
    b.classList.toggle("on", b.dataset.modo === modoInicio);
    b.setAttribute("aria-pressed", b.dataset.modo === modoInicio);
    b.disabled = S.modo === "real" && !S.canal && b.dataset.modo === "dos";
  });
}
$$("[data-modo]").forEach(b => b.onclick = () => { modoInicio = b.dataset.modo; mostrarModo(); });
for (const id of ["#nivel2","#nombre","#nombre2"]) $(id).addEventListener("input", mostrarModo);
$("#form-partida").onsubmit = async e => {
  e.preventDefault();
  if (!S || bloqueado()) return;
  const nivel = Number($("#nivel2").value);
  if (await post(S.modo === "real" ? "config" : "nueva", {
    nombre: $("#nombre").value, nombre2: $("#nombre2").value, modo: modoInicio, nivel, elo: nivel
  })) { inicioLocal = false; finVisto = null; sel = null; ir("partida"); }
  tick();
};

function dialogoHtml(titulo, descripcion, botones, clase = "") {
  return `<div class="dlg ${clase}"><h2 id="dialogo-titulo">${esc(titulo)}</h2><p>${esc(descripcion)}</p>${botones}</div>`;
}
function modal() {
  const r = S.resultado;
  const btn = (accion, texto, clase = "", valor = "") =>
    `<button class="btn ${clase}" data-m="${accion}" data-valor="${valor}" ${bloqueado() && accion !== "no" ? "disabled" : ""}>${esc(texto)}</button>`;
  const continuar = btn("no","Seguir jugando","primary");
  let html = "", lado = false;
  if (dialogo === "nueva") {
    html = dialogoHtml("¿Empezar otra partida?", "La partida actual se cierra. Después habrá que colocar las piezas en su posición inicial.",
      `<div class="acts">${continuar}${btn("nueva","Sí, empezar otra","danger")}</div>`);
  } else if (dialogo === "rendirse") {
    html = modoDos() ? dialogoHtml("¿Quién se rinde?", "La partida termina y gana la otra persona.",
      `<div class="acts lado-dos">${btn("rendirse", S.humano,"danger","w")}${btn("rendirse", S.robot,"danger","b")}${continuar}</div>`) :
      dialogoHtml("¿Te rindes?", "La partida termina y gana Cherry_Bot.",
        `<div class="acts">${continuar}${btn("rendirse","Sí, me rindo","danger","w")}</div>`);
  } else if (promocionLocal || S.promocion?.tipo === "elegir") {
    const p = promocionLocal || S.promocion;
    const t = promocionLocal ? "¿A qué coronas?" : "¿A qué coronaste?";
    html = dialogoHtml(t, promocionLocal ? `Elige la pieza para ${p.hasta}.` : `Elige la pieza que pusiste en ${p.hasta}.`,
      `<div class="opciones">${Object.entries(nombresPiezas).map(([k,v]) =>
        `<button class="opcion" data-m="corona" data-valor="${k}" ${bloqueado()?"disabled":""}>${imgPieza(k,p.c || "w")}${v}</button>`).join("")}</div>`, "corona");
  } else if (S.promocion?.tipo === "cambiar") {
    const p = S.promocion, nombre = nombresPiezas[p.pieza].toLowerCase();
    lado = true;
    html = dialogoHtml(`¡${S.robot} corona ${nombre}!`, `Cambia el peón de ${p.hasta} por ${nombre} de color negro.`,
      `<img class="grande" src="${ficheroPieza(p.pieza,"b")}" alt=""><div class="acts una">${btn("cambiada","Ya la cambié","primary")}</div>`);
  } else if (S.fase === "fin" && r && finVisto !== (S.partida || S.fens.join("|"))) {
    const gana = r.marcador === "0-1" ? "b" : r.marcador === "1-0" ? "w" : "";
    const nombre = gana === "b" ? S.robot : S.humano;
    const titulo = !gana ? (r.marcador === "*" ? "Partida cerrada" : "Tablas") :
      gana === "w" && !modoDos() ? `¡Ganaste, ${nombre}!` : `¡Ganó ${nombre}!`;
    html = `<div class="dlg">${gana ? `<div class="cara">${avatar(nombre,gana,gana==="b"&&!modoDos())}</div>` : ""}
      <h2 id="dialogo-titulo">${esc(titulo)}</h2><p>${esc(r.motivo)}</p><div class="marcador">${esc(r.marcador.replaceAll("1/2","½").replace("-"," – "))}<small>Blancas – Negras</small></div>
      <div class="acts">${btn("ver","Ver el tablero")}${S.modo === "simulado" || S.canal ? btn("otra","Jugar otra vez","primary") : ""}</div></div>`;
  }
  set("#modal", html);
  $("#modal").classList.toggle("hidden", !html);
  $("#modal").classList.toggle("lado", lado);
}
$("#modal").addEventListener("click", async e => {
  const b = e.target.closest("[data-m]");
  if (!b) return;
  const {m,valor} = b.dataset;
  if (m === "no") dialogo = null;
  else if (m === "ver") { finVisto = S.partida || S.fens.join("|"); ir("partida"); }
  else if (m === "nueva" || m === "otra") {
    if (S.modo === "simulado") { dialogo = null; finVisto = S.partida || S.fens.join("|"); abrirInicio(); }
    else if (await post("nueva")) { dialogo = null; finVisto = S.partida; }
  } else if (m === "rendirse") {
    if (await post("rendirse", {bando: valor})) dialogo = null;
  } else if (m === "corona") {
    const p = promocionLocal;
    if (p) { if (await enviarJugada(p.desde+p.hasta+valor, p.c)) promocionLocal = null; }
    else await post("corona", {pieza: valor});
  } else if (m === "cambiada") await post("cambiada");
  render(); tick();
});

// Gráficas y métricas del visor
const valor = (x,u = "") => Number.isFinite(x) ? x + u : "–";
const kv = (a,b) => `<div class="kv"><span class="muted">${esc(a)}</span><b>${esc(b)}</b></div>`;
const media = datos => datos.length ? datos.reduce((a,b) => a+b,0)/datos.length : null;
const unDecimal = (n,u = "") => Number.isFinite(n) ? n.toFixed(1)+u : "–";
function grafica(series, clase="spark", minimo=5) {
  const todas = series.flatMap(s=>s.datos).filter(Number.isFinite);
  if (!todas.length) return `<svg class="${clase}" viewBox="0 0 400 100"><text x="200" y="55" text-anchor="middle" fill="${tinta}">–</text></svg>`;
  const inferior=Math.min(...todas), superior=Math.max(...todas), rango=Math.max(minimo,superior-inferior);
  const base=(inferior+superior-rango)/2;
  const lineas = series.map(({datos,color,trazo}) => {
    const d = datos.map((n,i) => !Number.isFinite(n) ? "" :
      `${Number.isFinite(datos[i-1]) ? "L" : "M"}${i*390/Math.max(1,datos.length-1)+5},${94-(n-base)*88/rango}`).join(" ");
    return `<path d="${d}" fill="none" stroke="${color}" stroke-width="2" ${trazo ? 'stroke-dasharray="5 4"' : ""}/>`;
  }).join("");
  return `<svg class="${clase}" viewBox="0 0 400 100" preserveAspectRatio="none"><path d="M0 25H400M0 50H400M0 75H400" stroke="#E0CFAE"/>${lineas}</svg>`;
}
function tecnico() {
  const t=S.tele, info=S.info || {}, rev=info.revision || {}, final=rev.final;
  const punto=final ? `<circle cx="${175+Math.max(-160,Math.min(160,final.lado*10))}" cy="${150+Math.max(-135,Math.min(135,final.fondo*10))}" r="5" fill="${rojo}"/>` : "";
  const tabla=[["Error de lado",rev.lado],["Error de fondo",rev.fondo],["Corrección con la cámara",rev.correccion]];
  const cajas=[["Jugadas del robot",rev.jugadas],["Piezas movidas",rev.piezas],["Fallos",rev.fallos],["Vecinas movidas",rev.vecinas]];
  set("#v-tecnico", `<div class="grid2"><div class="panel"><span class="lbl">Brazo · ${S.modo === "real" ? "en vivo" : "simulado"}</span>
    ${kv("Fase",t.fase)}${kv("Error TCP",valor(t.error_mm," mm"))}${kv("Velocidad TCP",valor(t.vel_mm_s," mm/s"))}
    ${kv("Apertura pinza",valor(t.grip_mm," mm"))}${kv("Corriente pinza",valor(t.corriente_mA," mA"))}
    <h3>Error TCP (mm)</h3>${grafica([{datos:t.h_err,color:rojo}])}
    <span class="lbl">Velocidad (mm/s)</span>${grafica([{datos:t.h_vel,color:verde}])}
    <span class="lbl">Corriente pinza (mA)</span>${grafica([{datos:t.h_corr,color:"#B26A14"}])}</div>
    <div class="panel"><span class="lbl">Revisión de esta partida</span>
    <div class="cifras">${cajas.map(([t,n])=>`<div><b>${valor(n)}</b>${t}</div>`).join("")}</div>
    <h3>¿Dónde deja las piezas?</h3>
    <div class="zona"><div><svg viewBox="0 0 350 300" aria-label="Casilla con el punto medio de suelta">
     <rect x="10" y="10" width="330" height="280" fill="${claro}" stroke="${tinta}"/>
     <path d="M165 150H185M175 140V160" stroke="${tinta}"/>
     <circle cx="175" cy="150" r="85" fill="none" stroke="${tinta}" stroke-opacity=".45" stroke-dasharray="4 5"/>${punto}</svg>
     <div class="nota">${final ? `A ${unDecimal(Math.hypot(final.lado,final.fondo)," mm")} del centro` : "Aún sin jugadas"}</div></div>
     <table class="rev"><thead><tr><th>Medida</th><th>Promedio</th><th>Máximo</th></tr></thead><tbody>
       ${tabla.map(([l,d])=>`<tr><td>${l}</td><td>${unDecimal(d?.medio," mm")}</td><td>${unDecimal(d?.maximo," mm")}</td></tr>`).join("")}</tbody></table></div>
    <h3>Configuración en uso</h3>${(info.params||[]).map(([a,b])=>kv(a,b)).join("")}
    ${info.pid?.length ? `<div class="pid">${info.pid.map(([a,b])=>`<div>${esc(a)}<b>${esc(b)}</b></div>`).join("")}</div>` : ""}
    ${rev.comentarios?.length ? `<h3>Comentarios</h3>${rev.comentarios.map(x=>`<p>${esc(x)}</p>`).join("")}` : ""}</div></div>`);
}
function motores() {
  const t=S.tele, nombres=["Base","Hombro","Codo","Muñeca","Giro de muñeca","Pinza"];
  const tarjetas = nombres.map((n,i)=>{
    const pos=t.q[i], obj=t.q_obj[i], temp=t.temp[i], unidad=t.unidades?.[i] || "°";
    const color=temp>=58 ? rojo : temp>=50 ? "#B26A14" : temp != null ? verde : "#BBA682";
    return `<div class="motor"><div class="titulo"><h4>${n}</h4><span class="temp" style="--c:${color}">${valor(temp," °C")}</span></div>
      <div class="datos"><span class="pos">Posición<b>${valor(pos,unidad)}</b></span><span>Objetivo<b>${valor(obj,unidad)}</b></span>
      <span class="err">Error<b>${Number.isFinite(pos)&&Number.isFinite(obj) ? unDecimal(obj-pos,unidad) : "–"}</b></span></div>
      ${grafica([{datos:t.h_q?.[i] || [],color:rojo},{datos:t.h_q_obj?.[i] || [],color:tinta,trazo:true}],"grafica")}</div>`;
  }).join("");
  set("#v-motores", `<div class="cab"><span class="lbl">Motores del brazo</span><div class="leyenda"><span><i></i> Posición</span><span><i class="obj"></i> Objetivo</span></div></div><div class="motores">${tarjetas}</div>`);
}
function historial() {
  const piezaSan = san => /^O-O/.test(san || "") ? "k" : /^[KQRBN]/.test(san || "") ? san[0].toLowerCase() : "p";
  const ficha = (san,c) => san ? `<div class="jug">${imgPieza(piezaSan(san),c)} ${esc(san)}</div>` : "–";
  const datos = S.jugadas.filter(j=>j.negra || j.ok===false);
  const fila = j=>`<tr><td class="n">${j.n}</td><td>${ficha(j.blanca,"w")}</td><td>${ficha(j.negra,"b")}</td><td class="num">${valor(j.dur," s")}</td>
    <td class="num">${unDecimal(j.err_agarre," mm")}</td><td class="num">${unDecimal(j.err_soltar," mm")}</td>
    <td class="${j.ok === false ? "fallo" : "ok"}">${j.ok === true ? "✓" : j.ok === false ? esc(j.detalle || "Fallo") : "–"}</td></tr>`;
  const met = (l,n) => `<div class="cifra"><span>${l}</span><b>${n}</b></div>`;
  const datosDe = k=>datos.map(j=>j[k]).filter(Number.isFinite);
  set("#v-historial",`<div class="caja"><span class="lbl">Jugadas de la partida</span><div class="tabla-historial"><table><thead><tr><th>#</th>
    <th>${esc(S.humano)}</th><th>${esc(S.robot)}</th><th class="num">Tiempo del robot</th><th class="num">Error al agarrar</th><th class="num">Error al soltar</th><th>Resultado</th></tr></thead>
    <tbody>${S.jugadas.map(fila).join("")}</tbody></table></div></div>
    <aside class="caja"><span class="lbl">Resumen del robot</span>${met("Jugadas hechas",S.jugadas.filter(j=>j.negra).length)}
    ${met("Tiempo promedio",unDecimal(media(datosDe("dur"))," s"))}${met("Error al agarrar",unDecimal(media(datosDe("err_agarre"))," mm"))}
    ${met("Error al soltar",unDecimal(media(datosDe("err_soltar"))," mm"))}<a href="/api/pgn" class="btn">Descargar PGN</a></aside>`);
  const caja=$(".tabla-historial");
  const ultima = `${S.partida}:${S.sans.length}`;
  if (caja && ultimaFilaHistorial !== ultima) {
    caja.scrollTop = caja.scrollHeight;
    ultimaFilaHistorial = ultima;
  }
}

async function tick() {
  if (consulta) return;
  consulta = true;
  try {
    const respuesta = await fetch("/api/estado");
    if (!respuesta.ok) return;
    S = await respuesta.json();
    render();
  } catch (e) { $("#conn").textContent = "Reconectando al visor"; }
  finally { consulta = false; }
}
$$("[data-v]").forEach(b=>b.addEventListener("click",render));
ir("partida");
tick();
setInterval(tick,300);
