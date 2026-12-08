//! Self-contained HTML reports holding several charts.

use std::path::Path;

use crate::frame::{Body, Head};
use crate::style::html_css;
use crate::util::esc;
use crate::{Heatmap, LineChart};

/// Any chart a [`Report`] can hold.
#[derive(Clone, Debug)]
pub enum Chart {
    Line(LineChart),
    Heatmap(Heatmap),
}

impl From<LineChart> for Chart {
    fn from(c: LineChart) -> Self {
        Chart::Line(c)
    }
}

impl From<Heatmap> for Chart {
    fn from(c: Heatmap) -> Self {
        Chart::Heatmap(c)
    }
}

/// One HTML file with any number of charts. It needs no network access:
/// styles and script are inline. Every chart has a hover readout (also
/// reachable by keyboard: focus the chart, then use the arrow keys), a
/// table view with every value, and light/dark modes that follow the
/// system setting or a toggle.
///
/// ```no_run
/// use ferron_plot::{History, Report};
///
/// let mut h = History::new();
/// h.log("loss", 1, 0.9);
/// h.log("loss", 2, 0.4);
/// Report::new("Training run")
///     .chart(h.chart("Loss", &["loss"]).x_label("Epoch"))
///     .save("run.html")
///     .unwrap();
/// ```
#[derive(Clone, Debug)]
pub struct Report {
    title: String,
    charts: Vec<Chart>,
}

impl Report {
    pub fn new(title: impl Into<String>) -> Self {
        Report {
            title: title.into(),
            charts: Vec::new(),
        }
    }

    pub fn chart(mut self, chart: impl Into<Chart>) -> Self {
        self.charts.push(chart.into());
        self
    }

    pub fn to_html(&self) -> String {
        let mut figures = String::new();
        let mut data = Vec::new();
        for (i, chart) in self.charts.iter().enumerate() {
            let (head, body) = match chart {
                Chart::Line(c) => {
                    let layout = c.layout();
                    (c.head(&layout), c.body(&layout, 0.0))
                }
                Chart::Heatmap(c) => (c.head(), c.body(0.0)),
            };
            figures += &figure(i, &head, &body);
            data.push(body.json);
        }
        format!(
            "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">\
             <meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\
             <title>{title}</title><style>{css}</style></head>\
             <body class=\"fp-root\"><header class=\"fp-head\"><h1>{title}</h1>\
             <button id=\"fp-theme\" type=\"button\">Theme: auto</button></header>\
             <main>{figures}</main>\
             <script type=\"application/json\" id=\"fp-data\">[{data}]</script>\
             <script>{SCRIPT}</script></body></html>\n",
            title = esc(&self.title),
            css = html_css(),
            data = data.join(","),
        )
    }

    pub fn save(&self, path: impl AsRef<Path>) -> std::io::Result<()> {
        std::fs::write(path, self.to_html())
    }
}

fn figure(i: usize, head: &Head, body: &Body) -> String {
    let mut f = format!(
        "<figure class=\"fp-card\" id=\"fp-chart-{i}\"><h2>{}</h2>",
        esc(head.title)
    );
    if let Some(sub) = head.subtitle {
        f += &format!("<p class=\"fp-subtitle\">{}</p>", esc(sub));
    }
    if !head.legend.is_empty() {
        f += "<ul class=\"fp-legend\">";
        for (name, slot) in &head.legend {
            f += &format!(
                "<li><svg width=\"16\" height=\"8\" aria-hidden=\"true\">\
                 <line class=\"fp-l fp-s{slot}\" x1=\"1\" x2=\"15\" y1=\"4\" y2=\"4\"/></svg>{}</li>",
                esc(name)
            );
        }
        f += "</ul>";
    }
    f += &format!(
        "<div class=\"fp-wrap\"><svg class=\"fp-plot\" viewBox=\"0 0 {w} {h}\" width=\"{w}\" height=\"{h}\" tabindex=\"0\" role=\"img\" \
         aria-label=\"{label}. Use the arrow keys to read values; a table view follows.\">{svg}</svg>\
         <div class=\"fp-tip\" hidden></div></div>\
         <details class=\"fp-table\"><summary>Table view</summary><div class=\"fp-scroll\">{table}</div></details></figure>",
        w = body.width,
        h = body.height,
        label = esc(head.title),
        svg = body.svg,
        table = body.table,
    );
    f
}

/// Hover/keyboard readouts and the theme toggle. Labels from the data are
/// inserted with `textContent` only.
const SCRIPT: &str = r#"(()=>{
const NS='http://www.w3.org/2000/svg';
const root=document.documentElement,btn=document.getElementById('fp-theme');
const modes=['auto','light','dark'];
btn.addEventListener('click',()=>{const cur=root.dataset.theme||'auto';const next=modes[(modes.indexOf(cur)+1)%3];
if(next==='auto')delete root.dataset.theme;else root.dataset.theme=next;btn.textContent='Theme: '+next;});
const el=(tag,cls,text)=>{const e=document.createElement(tag);if(cls)e.className=cls;if(text!=null)e.textContent=text;return e;};
const svgEl=(tag,attrs)=>{const e=document.createElementNS(NS,tag);for(const k in attrs)e.setAttribute(k,attrs[k]);return e;};
function tipRow(tip,slot,value,name){const r=el('div','fp-tip-row');
if(slot){const k=svgEl('svg',{width:14,height:8,'aria-hidden':'true'});k.appendChild(svgEl('line',{class:'fp-l fp-s'+slot,x1:1,x2:13,y1:4,y2:4}));r.appendChild(k);}
r.appendChild(el('strong',null,value));if(name)r.appendChild(el('span',null,name));tip.appendChild(r);}
function place(svg,wrap,tip,sx,sy){const vb=svg.viewBox.baseVal,r=svg.getBoundingClientRect(),w=wrap.getBoundingClientRect();
const k=r.width/vb.width,ox=r.left-w.left,oy=r.top-w.top;tip.hidden=false;
let left=ox+sx*k+14;if(left+tip.offsetWidth>w.width)left=ox+sx*k-14-tip.offsetWidth;
tip.style.left=Math.max(0,left)+'px';tip.style.top=Math.max(0,oy+sy*k-tip.offsetHeight/2)+'px';}
function svgPoint(svg,e){const vb=svg.viewBox.baseVal,r=svg.getBoundingClientRect();
return{x:(e.clientX-r.left)*vb.width/r.width,y:(e.clientY-r.top)*vb.height/r.height};}
function initLine(c,svg,wrap,tip){const layer=svg.querySelector('.fp-hover');let cur=-1;
const show=i=>{cur=i;const col=c.cols[i];layer.replaceChildren();
layer.appendChild(svgEl('line',{class:'fp-cross',x1:col[0],x2:col[0],y1:c.top,y2:c.bottom}));
let minY=c.bottom;for(const [s,py] of col[2]){layer.appendChild(svgEl('circle',{class:'fp-d'+(s+1),cx:col[0],cy:py,r:4}));minY=Math.min(minY,py);}
tip.replaceChildren(el('div','fp-tip-head',col[1]));
for(const [s,,v] of col[2])tipRow(tip,c.series.length>1?s+1:0,v,c.series.length>1?c.series[s]:'');
place(svg,wrap,tip,col[0],(minY+c.bottom)/2);};
const hide=()=>{layer.replaceChildren();tip.hidden=true;};
const nearest=x=>{let lo=0,hi=c.cols.length-1;while(lo<hi){const m=(lo+hi)>>1;if(c.cols[m][0]<x)lo=m+1;else hi=m;}
if(lo>0&&x-c.cols[lo-1][0]<c.cols[lo][0]-x)lo--;return lo;};
if(!c.cols.length)return;
svg.addEventListener('pointermove',e=>show(nearest(svgPoint(svg,e).x)));
svg.addEventListener('pointerleave',()=>{if(document.activeElement!==svg)hide();});
svg.addEventListener('focus',()=>show(cur<0?c.cols.length-1:cur));svg.addEventListener('blur',hide);
svg.addEventListener('keydown',e=>{const n=c.cols.length;let i=cur<0?n-1:cur;
if(e.key==='ArrowLeft')i=Math.max(0,i-1);else if(e.key==='ArrowRight')i=Math.min(n-1,i+1);
else if(e.key==='Home')i=0;else if(e.key==='End')i=n-1;else if(e.key==='Escape'){hide();return;}else return;
e.preventDefault();show(i);});}
function initHeat(c,svg,wrap,tip){const rects=[...svg.querySelectorAll('[data-c]')];let cur=-1;
const show=i=>{if(cur>=0)rects[cur].classList.remove('fp-hot');cur=i;rects[i].classList.chart('fp-hot');
const [v,name,detail]=c.cells[i];tip.replaceChildren();tipRow(tip,0,v,name);if(detail)tip.appendChild(el('div','fp-tip-head',detail));
const r=Math.floor(i/c.cols),q=i%c.cols;place(svg,wrap,tip,c.gx+(q+1)*c.s,c.gy+(r+0.5)*c.s);};
const hide=()=>{if(cur>=0)rects[cur].classList.remove('fp-hot');tip.hidden=true;};
svg.addEventListener('pointermove',e=>{const p=svgPoint(svg,e);const q=Math.floor((p.x-c.gx)/c.s),r=Math.floor((p.y-c.gy)/c.s);
if(q>=0&&q<c.cols&&r>=0&&r<c.rows)show(r*c.cols+q);else hide();});
svg.addEventListener('pointerleave',()=>{if(document.activeElement!==svg)hide();});
svg.addEventListener('focus',()=>show(cur<0?0:cur));svg.addEventListener('blur',hide);
svg.addEventListener('keydown',e=>{let i=cur<0?0:cur;const r=Math.floor(i/c.cols),q=i%c.cols;
if(e.key==='ArrowLeft'&&q>0)i--;else if(e.key==='ArrowRight'&&q<c.cols-1)i++;
else if(e.key==='ArrowUp'&&r>0)i-=c.cols;else if(e.key==='ArrowDown'&&r<c.rows-1)i+=c.cols;
else if(e.key==='Escape'){hide();return;}else if(!e.key.startsWith('Arrow'))return;
e.preventDefault();show(i);});}
JSON.parse(document.getElementById('fp-data').textContent).forEach((c,i)=>{
const fig=document.getElementById('fp-chart-'+i),svg=fig.querySelector('svg.fp-plot'),wrap=fig.querySelector('.fp-wrap'),tip=fig.querySelector('.fp-tip');
if(c.kind==='line')initLine(c,svg,wrap,tip);else initHeat(c,svg,wrap,tip);});
})();"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn report_embeds_every_chart_and_escapes_data() {
        let html = Report::new("Run </script>")
            .chart(LineChart::new("Loss").values("train", [1.0, 0.5]))
            .chart(Heatmap::confusion_matrix("CM", &[vec![1, 0], vec![0, 1]], &["a", "</script>"]))
            .to_html();
        assert!(html.contains("id=\"fp-chart-0\"") && html.contains("id=\"fp-chart-1\""));
        // The only closing script tags are the two the report writes itself.
        assert_eq!(html.matches("</script>").count(), 2);
        assert!(html.contains("<details class=\"fp-table\">"));
    }
}
