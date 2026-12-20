// Plotly 分类轴用序号定位。缩放结束后吸附至完整 K 线，并保留两端各半根。
function visibleWindow(range, length) {
    const count = Math.min(length, Math.max(1, Math.round(range[1] - range[0])));
    const first = Math.max(0, Math.min(length - count, Math.round(range[0] + .5)));
    return [first, first + count - 1];
}

function axisWindow(event, length, initial) {
    for (const axis of ["xaxis", "xaxis2"]) {
        if (event[axis + ".autorange"]) return initial;
        const key = axis + ".range";
        const range = event[key] || [event[key + "[0]"], event[key + "[1]"]];
        if (range.every(Number.isFinite)) return visibleWindow(range, length);
    }
    return null;
}

function scales(data, first, last) {
    const c = data[0];
    let low = first, high = first, peak = 0;
    for (let i = first; i <= last; i++) {
        if (c.low[i] < c.low[low]) low = i;
        if (c.high[i] > c.high[high]) high = i;
    }
    let min = c.low[low], max = c.high[high];
    for (const trace of data.slice(1)) {
        for (let i = first; i <= last; i++) {
            const value = trace.y[i];
            if (!Number.isFinite(value)) continue; // 均线预热期的 null 不能当成零。
            if (trace.yaxis === "y2") {
                peak = Math.max(peak, value);
            } else {
                min = Math.min(min, value);
                max = Math.max(max, value);
            }
        }
    }
    const pad = (max - min) * .085 || Math.max(Math.abs(max) * .005, .001);
    return {price: [min - pad, max + pad], volume: [0, peak * 1.12 || 1], low, high};
}

function indexAt(ratio, first, last) {
    return Math.min(last, Math.max(first, first + Math.floor(ratio * (last - first + 1))));
}

function quoteAt(c, i) {
    const previous = c.close[i - 1];
    return {date: c.x[i], open: c.open[i], high: c.high[i], low: c.low[i], close: c.close[i],
            change: previous > 0 && c.close[i] > 0 ? (c.close[i] / previous - 1) * 100 : null};
}

function tickStep(span, target) {
    const raw = span / target;
    const factor = 10 ** Math.floor(Math.log10(raw));
    return factor * [1, 2, 2.5, 5, 10].find(k => k >= raw / factor);
}

function initChart() {
    const el = id => document.getElementById(id);
    const plot = el("plot"), board = el("board");
    const {data, layout} = JSON.parse(el("figure").textContent);
    const cfg = JSON.parse(el("config").textContent);
    const {defaultWindow, etf, period} = layout.meta;
    const candle = data[0], dates = candle.x, size = dates.length;
    const bars = data.find(t => t.type === "bar");
    const priceLines = data.filter(t => t.type === "scatter" && t.yaxis === "y");
    const volumeLines = data.filter(t => t.type === "scatter" && t.yaxis === "y2");
    const names = {"BOLL-upper":"上轨","BOLL-mid":"中轨","BOLL-lower":"下轨"};
    const red = candle.increasing.line.color, green = candle.decreasing.line.color;
    const cursor = el("cursor"), level = el("level");
    const margin = layout.margin;
    const num = (v, digits) => !Number.isFinite(v) ? "—" : v.toLocaleString("en-US",
        {minimumFractionDigits:digits, maximumFractionDigits:digits});
    const price = v => num(v, etf || Math.abs(v) < 10 ||
        Math.abs(v*100 - Math.round(v*100)) > 1e-7 ? 3 : 2);
    const volume = v => !Number.isFinite(v) ? "—" : v >= 1e8 ? num(v/1e8,2)+"亿" : v >= 1e4 ? num(v/1e4,1)+"万" : num(v,0);
    const span = (name, value, color) => {
        const node = document.createElement("span");
        if (name) {
            const label = document.createElement("i");
            label.textContent = name;
            node.append(label);
        }
        node.append(value);
        if (color) node.style.color = color;
        return node;
    };
    let first, last, bounds, active = -1;

    function read(i) {
        if (active === i) return;
        active = i;
        const q = quoteAt(candle, i);
        const color = q.change > 0 ? red : q.change < 0 ? green : "#e3edf9";
        const change = q.change === null ? "—" : (q.change > 0 ? "+" : "") + num(q.change,2) + "%";
        el("read").replaceChildren(span("", q.date, "#ecf4fc"), span("开",price(q.open)),
            span("高",price(q.high)), span("低",price(q.low)), span("收",price(q.close),color),
            span("涨跌幅",change,color), span("量",num(bars.y[i],0)));
        function reading(t, fmt) {
            const v = t.y[i], prev = t.y[i-1];
            const diff = Number.isFinite(v) && Number.isFinite(prev) ? v - prev : 0;
            const arrow = Math.abs(diff)<1e-6 ? "" : diff > 0 ? "↑" : "↓";
            return span("", (names[t.name] || t.name) + " " + fmt(v) + arrow, t.line.color);
        }
        el("averages").replaceChildren(...priceLines.map(t => reading(t, v => num(v,3))));
        el("volume").replaceChildren(span("", "成交量（缓存原值） " + volume(bars.y[i]), "#dfebfa"),
            ...volumeLines.map(t => reading(t,volume)));
    }

    function clearCursor() {
        cursor.style.display = level.style.display = "none";
        read(last);
    }

    function setWindow(start, end) {
        first = start;
        last = end;
        bounds = scales(data, first, last);
        const count = last-first+1;
        el("extent").textContent = period + "　" + dates[first] + " — " + dates[last] + "　" + count + " 根";
        for (const b of document.querySelectorAll("[data-count]")) {
            const n = b.dataset.count;
            b.hidden = +n >= size;
            b.classList.toggle("active", last === size-1 && (n === "all" ? count === size : count === +n));
        }
        clearCursor();
        const width = Math.max(1, board.clientWidth - margin.l - margin.r);
        const step = Math.max(1, Math.ceil(count / Math.max(1, Math.floor(width/103))));
        const ticks = [];
        for (let i = first + Math.floor(step/2); i <= last; i += step) ticks.push(dates[i]);
        const cap = bounds.volume[1];
        const volStep = Math.max(1, tickStep(cap, 3));
        const volTicks = [0];
        for (let n = volStep; n <= cap; n += volStep) volTicks.push(n);
        const priceStep = tickStep(bounds.price[1]-bounds.price[0], 9);
        const labels = [];
        for (const field of ["high", "low"]) {
            const i = bounds[field], v = candle[field][i], right = i > (first+last)/2;
            labels.push({xref:"x", yref:"y", x:dates[i], y:v, showarrow:false,
                text:right ? price(v)+" →" : "← "+price(v), font:{size:11,color:"#e4edf9"},
                xanchor:right?"right":"left", xshift:right?-3:3, yanchor:field==="high"?"bottom":"top"});
        }
        const range = [first-.5, last+.5];
        const precision = Math.max(etf ? 3 : 2,
            Math.min(6, Math.ceil(-Math.log10((bounds.price[1]-bounds.price[0])/9))));
        return {"xaxis.range":range, "xaxis2.range":range, "xaxis.autorange":false, "xaxis2.autorange":false,
                "xaxis.tickvals":ticks, "xaxis2.tickvals":ticks,
                "yaxis.range":bounds.price, "yaxis.dtick":priceStep, "yaxis.tickformat":",."+precision+"f",
                "yaxis2.range":bounds.volume, "yaxis2.tickvals":volTicks, "yaxis2.ticktext":volTicks.map(volume),
                annotations:labels};
    }

    function resize() {
        const height = Math.max(240, window.innerHeight - board.offsetTop - 1);
        board.style.height = height+"px";
        const gap = (layout.yaxis.domain[0]+layout.yaxis2.domain[1])/2;
        el("volume").style.top = (margin.t + (height-margin.t-margin.b)*(1-gap))+"px";
    }

    // bar 和 candlestick 共用分类轴。指针落在均线、空白处或量柱时也按同一根读数。
    function pointer(e) {
        const box = board.getBoundingClientRect();
        const width = box.width-margin.l-margin.r, height = box.height-margin.t-margin.b;
        const x = e.clientX-box.left-margin.l, y = e.clientY-box.top-margin.t;
        if (e.buttons || x<0 || x>width || y<0 || y>height) return clearCursor();
        const i = indexAt(x/width, first, last);
        read(i);
        const px = margin.l + (i-first+.5)*width/(last-first+1);
        Object.assign(cursor.style, {display:"block",left:px+"px",top:margin.t+"px",height:height+"px"});
        cursor.firstElementChild.textContent = dates[i];
        cursor.firstElementChild.style.left = Math.max(45-px, Math.min(0,box.width-45-px))+"px";
        const pos = 1-y/height;
        const axis = pos >= layout.yaxis.domain[0] ? "yaxis" : "yaxis2";
        const [bottom, top] = layout[axis].domain;
        if (pos>top || pos<bottom) { level.style.display="none"; return; }
        const [lo, hi] = axis==="yaxis" ? bounds.price : bounds.volume;
        Object.assign(level.style,{display:"block",left:margin.l+"px",top:(margin.t+y)+"px",width:width+"px"});
        const value = lo+(hi-lo)*(pos-bottom)/(top-bottom);
        level.firstElementChild.textContent = axis==="yaxis" ? price(value) : volume(value);
    }

    const apply = (a,b) => Plotly.relayout(plot, setWindow(a,b));
    const initial = setWindow(...defaultWindow);
    resize();
    for (const [key,value] of Object.entries(initial)) {
        const [axis,attr] = key.split(".");
        if (attr) layout[axis][attr] = value;
        else layout[axis] = value;
    }
    Plotly.newPlot(plot, data, layout, cfg).then(() => {
        plot.on("plotly_relayout", event => {
            const next = axisWindow(event, size, defaultWindow);
            if (!next || event.annotations) return;
            apply(...next);
        });
        for (const b of document.querySelectorAll("[data-count]")) {
            b.onclick = () => apply(Math.max(0, size-(+b.dataset.count || size)), size-1);
        }
        const reset = () => apply(...defaultWindow);
        el("reset").onclick = reset;
        // Plotly 会接管拖动层的 DOM 双击；等原生重置结束后再恢复默认窗口。
        plot.on("plotly_doubleclick", () => requestAnimationFrame(reset));
        board.addEventListener("dblclick", reset, true);
        board.addEventListener("pointermove",pointer);
        board.addEventListener("pointerleave",clearCursor);
        window.addEventListener("resize", () => {
            resize();
            Plotly.Plots.resize(plot);
            apply(first,last);
        });
    });
}

if (typeof document !== "undefined") initChart();
if (typeof module !== "undefined") module.exports = {scales, axisWindow, indexAt, visibleWindow, quoteAt, tickStep};
