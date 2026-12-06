/** Custom research workspace. All scientific values come from the local API. */
const $ = (s, root = document) => root.querySelector(s);
const esc = (v) => String(v ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const num = (v, digits = 3) => v == null ? '—' : Number(v).toFixed(digits);
const pct = (v) => v == null ? '—' : `${(v * 100).toFixed(1)}%`;
const title = (s) => String(s).replaceAll('_', ' ').replace(/\b\w/g, c => c.toUpperCase());
const names = {overview:'Overview',predict:'Prediction lab',evidence:'Research evidence',explain:'Model insights',guide:'Project walkthrough'};
const metrics = {macro_f1:'Macro F1',high_risk_recall:'High-risk recall',severe_under_triage:'High-to-low error rate',log_loss:'Log loss'};
const colors = ['#087c68','#7763b9','#b66a31','#3779aa','#ad597a'];
const state = {dataset:'tanzania',stratum:'reduced',view:'overview',context:null,version:0};
let epoch = 0;
let activeRows = [];
let activeColumns = [];
let toastTimer;

async function api(path, options = {}) {
  const response = await fetch(`/api/${path}`, options);
  const data = await response.json();
  if (!response.ok) {
    const detail = Array.isArray(data.detail) ? data.detail.map(x => `${x.loc?.slice(1).join('.')}: ${x.msg}`).join('; ') : data.detail;
    throw new Error(detail || 'The request could not be completed.');
  }
  return data;
}
const evidence = (name) => api(`evidence/${state.dataset}/${name}`);
const schema = (stratum = state.stratum) => state.context?.[state.dataset]?.[stratum];
const recipeName = (stratum) => {
  const recipe = schema(stratum)?.recipe;
  if (!recipe) return 'Frozen recipe';
  return `${title(recipe.model || '')}${recipe.method === 'sigmoid' ? ' · sigmoid' : ''}`;
};
function notify(message) { clearTimeout(toastTimer); $('#toast').textContent = message; $('#toast').hidden = false; toastTimer = setTimeout(() => $('#toast').hidden = true, 4500); }
function errorBox(error) { return `<div class="error" role="alert">${esc(error.message || error)}</div>`; }
function heading(eyebrow, name, subtitle, tag='') { return `<div class="page-heading"><div><div class="eyebrow muted">${esc(eyebrow)}</div><h1>${esc(name)}</h1><p>${esc(subtitle)}</p></div>${tag ? `<span class="badge green">${esc(tag)}</span>` : ''}</div>`; }
function options(values, selected) { return values.map(v => {const [key,label] = Array.isArray(v) ? v : [v,title(v)]; return `<option value="${esc(key)}" ${key===selected?'selected':''}>${esc(label)}</option>`;}).join(''); }
function control(id, label, values, selected) { return `<label class="control" for="${id}">${esc(label)}<select id="${id}">${options(values,selected)}</select></label>`; }
function tabs() {
  const choices = [['full','Full measurements'],['reduced','Reduced measurements']];
  if(state.view==='predict') choices.push(['glucose','Basic + glucose']);
  return `<div class="tabs" aria-label="Measurement scenario">${choices.map(([key,label])=>`<button data-stratum="${key}" aria-pressed="${state.stratum===key}">${label}</button>`).join('')}</div>`;
}
function bindTabs(callback) { document.querySelectorAll('[data-stratum]').forEach(b => b.onclick = () => {state.stratum = b.dataset.stratum; state.version++; callback();}); }
function stat(label,value,detail,accent=false) { return `<div class="stat"><div class="label">${esc(label)}</div><strong class="${accent?'accent':''}">${esc(value)}</strong><small>${esc(detail)}</small></div>`; }
function comparison(full,reduced,key,label=metrics[key]) { return `<div class="comparison-row"><div class="comparison-title">${esc(label)}</div><div class="bars">${[full,reduced].map((r,i)=>`<div class="bar-line"><div class="bar-track"><div class="bar-fill ${i?'reduced':''}" style="width:${Math.max(0,Math.min(100,r[key]*100))}%"></div></div><b>${pct(r[key])}</b></div>`).join('')}</div></div>`; }
const legend = `<div class="legend"><span><i></i>Full</span><span><i class="reduced"></i>Reduced</span></div>`;
function table(rows,columns) {
  if (!rows.length) return '<p class="muted">No observations match this selection.</p>';
  return `<div class="data-wrap" tabindex="0" aria-label="Scrollable evidence table"><table><thead><tr>${columns.map(c=>`<th scope="col">${esc(title(c))}</th>`).join('')}</tr></thead><tbody>${rows.map(r=>`<tr>${columns.map(c=>`<td>${typeof r[c]==='number' ? (Number.isInteger(r[c])?r[c].toLocaleString():num(r[c],4)) : esc(r[c] ?? '—')}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
}
function saveCSV() {
  if (!activeRows.length) return;
  const cell = v => `"${String(v ?? '').replaceAll('"','""')}"`;
  const csv = [activeColumns.map(cell).join(','), ...activeRows.map(r=>activeColumns.map(c=>cell(r[c])).join(','))].join('\r\n');
  const url = URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));
  const link = document.createElement('a'); link.href=url; link.download=`maternal-risk-${state.dataset}-evidence.csv`; link.click(); setTimeout(()=>URL.revokeObjectURL(url),1000);
}
function matrices(records) {
  const labels=state.dataset==='tanzania'?['Low','High']:['Low','Mid','High'];
  return `<div class="grid equal spaced">${records.map(r=>`<section class="card"><h2>${title(r.stratum)} · confusion matrix</h2><p class="small muted">Rows: actual class · Columns: predicted class</p><div class="matrix" style="grid-template-columns:repeat(${labels.length+1},1fr)"><div></div>${labels.map(l=>`<div class="matrix-label">${l}</div>`).join('')}${r.confusion_matrix.map((row,i)=>`<div class="matrix-label">${labels[i]}</div>${row.map((v,j)=>`<div style="background:${i===j?'#dff0e8':'#f7eee7'}">${v.toLocaleString()}</div>`).join('')}`).join('')}</div><p class="small muted">${r.n.toLocaleString()} held-out records · ${r.n_high.toLocaleString()} high risk</p></section>`).join('')}</div>`;
}
/** SVG plot with a data-table alternative. Null points break the line. */
function lineChart(series,{xLabel='',yLabel='',xCategories=null,unit=false,diagonal=false}={}) {
  const valid=series.flatMap(s=>s.points).filter(p=>p.y!=null&&Number.isFinite(p.y));
  if (!valid.length) return '<p class="muted">No defined values for this selection.</p>';
  const w=760,h=320,m={l:62,r:24,t:18,b:60};
  const xs=series.flatMap(s=>s.points.map(p=>p.x));
  const xmin=Math.min(0,...xs),xmax=Math.max(1,...xs);
  const ymin=unit?0:Math.min(0,...valid.map(p=>p.y));
  const ymax=unit?1:Math.max(0.001,...valid.map(p=>p.y))*1.12;
  const X=x=>m.l+(x-xmin)/(xmax-xmin)*(w-m.l-m.r),Y=y=>h-m.b-(y-ymin)/(ymax-ymin)*(h-m.t-m.b);
  let grid='';
  for(let i=0;i<5;i++){const y=ymin+(ymax-ymin)*i/4;grid+=`<line x1="${m.l}" x2="${w-m.r}" y1="${Y(y)}" y2="${Y(y)}" stroke="#e3eaee"/><text x="${m.l-10}" y="${Y(y)+4}" text-anchor="end" font-size="12" fill="#61727b">${num(y,2)}</text>`;}
  const ticks=xCategories?xCategories.map((label,x)=>({x,label})):Array.from({length:5},(_,i)=>({x:xmin+(xmax-xmin)*i/4,label:num(xmin+(xmax-xmin)*i/4,2)}));
  grid+=ticks.map(t=>`<text x="${X(t.x)}" y="${h-m.b+25}" text-anchor="middle" font-size="12" fill="#61727b">${esc(t.label)}</text>`).join('');
  const paths=series.map((s,i)=>{
    let path='',connected=false;
    s.points.forEach(p=>{if(p.y==null||!Number.isFinite(p.y)){connected=false;return;} path+=`${connected?'L':'M'}${X(p.x)},${Y(p.y)} `;connected=true;});
    return `<path d="${path}" fill="none" stroke="${colors[i%colors.length]}" stroke-width="2.6"/>`+s.points.filter(p=>p.y!=null&&Number.isFinite(p.y)).map(p=>`<circle cx="${X(p.x)}" cy="${Y(p.y)}" r="4" fill="${colors[i%colors.length]}"><title>${esc(s.name)}: ${num(p.y,4)}</title></circle>`).join('');
  }).join('');
  return `<div class="legend">${series.map((s,i)=>`<span><i style="background:${colors[i%colors.length]}"></i>${esc(s.name)}</span>`).join('')}${diagonal?'<span>Dashed: ideal calibration</span>':''}</div><div class="chart-wrap"><svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(yLabel)} by ${esc(xLabel)}"><title>${esc(yLabel)} by ${esc(xLabel)}</title>${grid}${diagonal?`<line x1="${X(0)}" y1="${Y(0)}" x2="${X(1)}" y2="${Y(1)}" stroke="#94a4ad" stroke-dasharray="6 5"/>`:''}${paths}<text x="${w/2}" y="${h-6}" text-anchor="middle" font-size="13" fill="#61727b">${esc(xLabel)}</text><text x="15" y="${h/2}" transform="rotate(-90 15 ${h/2})" text-anchor="middle" font-size="13" fill="#61727b">${esc(yLabel)}</text></svg></div>`;
}
async function overview() {
  const [records,resources]=await Promise.all([evidence('metrics'),evidence('resources')]);
  const full=records.find(r=>r.stratum==='full'),reduced=records.find(r=>r.stratum==='reduced');
  const fields=schema('full')?.fields || [], reducedFields=schema('reduced')?.recipe.columns || [];
  const n=fields.length; const tz=state.dataset==='tanzania';
  return `<section class="hero"><div><span class="eyebrow">RESOURCE-AWARE MATERNAL HEALTH</span><h1>Less data.<br><em>Clearer trade-offs.</em></h1><p>Explore how available measurements shape maternal risk classification. Compare the evidence, then try the frozen models.</p><div class="button-row"><a class="button primary" href="#predict">Open prediction lab</a><a class="button" href="#evidence">Explore results</a></div></div><div class="hero-art" aria-label="${n} full measurements, ${reducedFields.length} reduced measurements"><div class="orb"></div><div class="orb-label"><strong>${n} / ${reducedFields.length}</strong><small>full / reduced</small></div><span class="orb-tag one">Routine measurements</span><span class="orb-tag two">Risk classification</span><span class="orb-tag three">${tz?'2':'3'} classes</span></div></section>
  <div class="stats">${stat('Held-out records',full.n.toLocaleString(),`${title(state.dataset)} · separate task`)}${stat('Full model macro F1',num(full.macro_f1),'Balanced across classes',true)}${stat('Reduced high-risk recall',pct(reduced.high_risk_recall),'Read alongside false positives')}${stat('Reduced model size',`${num(resources.find(r=>r.stratum==='reduced').bytes/1e6,2)} MB`,'Serialized pipeline · decimal MB')}</div>
  <div class="grid"><section class="card"><div class="card-header"><div><h2>The measurement trade-off</h2><p>Full versus reduced · held-out evaluation</p></div><span class="badge green">Verified evidence</span></div>${legend}${comparison(full,reduced,'macro_f1')}${comparison(full,reduced,'high_risk_recall')}${comparison(full,reduced,'severe_under_triage')}<p class="note">Macro F1 and recall: higher is better. High-to-low error: lower is better. <a class="metric-link" href="#evidence">View uncertainty and confusion matrices</a></p></section>
  <section class="card"><div class="card-header"><div><h2>What the results tell us</h2><p>${title(state.dataset)} · study interpretation</p></div></div><div class="insight"><strong>${tz?'More high-risk detections, more false alarms.':'Fewer laboratory measurements, lower recall.'}</strong><p>${tz?'The reduced model detects more high-risk labels, but sends more low-risk records to the high-risk class. Higher recall does not mean better overall classification.':'The reduced model loses high-risk recall. This comparison changes both measurement availability and model family; inspect development tiers to isolate measurement removal.'}</p></div><h3>Available measurement sets</h3><div class="measurement-chips">${fields.map(f=>`<span class="chip ${reducedFields.includes(f.key)?'':'removed'}">${esc(f.label)}</span>`).join('')}</div><p class="small muted">Crossed-out measurements are excluded from the reduced recipe.</p><a class="metric-link" href="#guide">Understand the study</a></section></div>`;
}
function predictionEmpty() { return `<div class="result-empty"><span class="empty-symbol" aria-hidden="true">⌁</span><h2>Your model output appears here</h2><p>Run the example to inspect the predicted label and probability of each class.</p><span class="badge">No inputs saved</span></div>`; }
function predictionPage() {
  const model=schema(); if(!model) return errorBox('Recipe schema could not be loaded. Reload the workspace.');
  return `${heading('MODEL INFERENCE','Prediction lab','Explore a synthetic example using the selected dataset’s own input schema.',title(state.dataset))}${tabs()}${state.stratum==='glucose'?'<p class="note"><strong>Development extension:</strong> '+(state.dataset==='tanzania'?'Four inputs: age, temperature, pulse, and glucose; no blood pressure.':'Seven inputs, including glucose and excluding HbA1c.')+' Random Forest trained on development records only; no held-out evaluation for this extension. Glucose uses the unresolved dataset scale, not a confirmed glucometer unit.</p>':''}<div class="prediction-layout"><section class="card"><div class="card-header"><div><h2>Measurements</h2><p>${model.fields.length} inputs · ${esc(recipeName(state.stratum))}</p></div><button class="button quiet" id="reset">Reset example</button></div><form id="prediction-form"><div class="form-grid">${model.fields.map(f=>`<div class="field"><label for="input-${f.key}">${esc(f.label)}</label><span class="unit">${esc(f.unit)}</span><input type="number" id="input-${f.key}" name="${f.key}" value="${f.example}" step="any" required aria-label="${esc(f.label)}"><label class="check"><input type="checkbox" data-missing="${f.key}">Unavailable</label></div>`).join('')}</div><div class="form-actions"><p class="status-text">${model.available?(state.stratum==='glucose'?'Development pipeline ready':'Frozen pipeline ready'):'Local model not found'}</p><button type="submit" class="button primary" ${model.available?'':'disabled'}>Run prediction</button></div></form>${model.available?'':errorBox('Restore matching models/final_v1 artifacts to enable inference. Research evidence remains available.')}<p class="note">Examples are invented source-scale values. Mark missing measurements explicitly. The saved pipeline handles imputation; unresolved units are labeled above.</p></section><section class="card" id="prediction-output" aria-live="polite">${predictionEmpty()}</section></div>`;
}
function bindPrediction() {
  bindTabs(render);
  const form=$('#prediction-form'); if(!form)return;
  $('#reset').onclick=()=>{state.version++;render();};
  function invalidate(){state.version++;$('#prediction-output').innerHTML=predictionEmpty();}
  form.addEventListener('input',invalidate);
  form.querySelectorAll('[data-missing]').forEach(c=>c.onchange=()=>{const input=$(`#input-${c.dataset.missing}`); input.disabled=c.checked;input.required=!c.checked;invalidate();});
  form.onsubmit=async event=>{
    event.preventDefault();const version=++state.version;const dataset=state.dataset,stratum=state.stratum;
    const values={}; schema().fields.forEach(f=>values[f.key]=$(`[data-missing="${f.key}"]`).checked?null:Number($(`#input-${f.key}`).value));
    const button=$('button[type=submit]',form);button.disabled=true;button.textContent='Running model…';
    $('#prediction-output').innerHTML='<div class="loading">Checking the saved model and computing probabilities…</div>';
    try{
      const result=await api('predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({dataset,stratum,values})});
      if(version!==state.version||state.view!=='predict')return;
      $('#prediction-output').innerHTML=`<div class="card-header"><div><h2>Model output</h2><p>${title(dataset)} · ${stratum} measurements</p></div><span class="badge green">Prediction complete</span></div><div class="result-banner ${esc(result.label)}"><span class="eyebrow">PREDICTED DATASET LABEL</span><strong>${esc(result.label)} risk</strong></div><h3>Class probabilities</h3>${Object.entries(result.probabilities).map(([label,p])=>`<div class="probability"><label>${esc(label)} risk <strong>${pct(p)}</strong></label><div class="bar-track"><div class="bar-fill" style="width:${p*100}%;background:${label==='high'?'#ba7744':label==='mid'?'#7763b9':'#087c68'}"></div></div></div>`).join('')}<p class="note">Imputed measurements: ${result.missing.length?result.missing.map(k=>esc(schema().fields.find(f=>f.key===k)?.label||k)).join(', '):'none'}.<br>Probabilities describe the model’s label estimates. They are not per-input feature explanations.</p><a class="metric-link" href="#explain">Explore model-level insights</a>`;
    }catch(error){if(version===state.version&&state.view==='predict')$('#prediction-output').innerHTML=errorBox(error);}
    finally{button.disabled=false;button.textContent='Run prediction';}
  };
}
function researchPage() {
  return `${heading('MEASUREMENT AVAILABILITY','Research evidence','Compare frozen test results with development-only experiments.','Verified on read')}<div class="toolbar">${control('evidence-view','Evidence view',[['performance','Held-out performance'],['calibration','Calibration'],['resources','Model resources'],['tiers','Development tiers'],['missingness','Development missingness'],['ablations','Development ablations']],'performance')}${control('metric','Metric',Object.entries(metrics),'macro_f1')}<div id="extra-controls"></div><button id="download" class="button" disabled>Download table</button></div><div id="evidence-content" aria-live="polite"></div>`;
}
let evidenceVersion=0;
async function updateResearch(reset=true) {
  const token=++evidenceVersion;const dataset=state.dataset;const view=$('#evidence-view').value,key=$('#metric').value;
  $('#evidence-content').innerHTML='<div class="loading">Verifying research evidence…</div>';$('#download').disabled=true;
  const extras=$('#extra-controls');if(reset) extras.innerHTML='';
  $('#metric').disabled=['calibration','resources'].includes(view);
  try{
    let html='',rows=[],columns=[];
    if(view==='performance'){
      const [records,bounds]=await Promise.all([evidence('metrics'),evidence('intervals')]);
      rows=bounds.filter(r=>r.metric===key);columns=['comparison','estimate','lower','upper','valid_replicates','total_replicates'];
      // Column naming is taken from the frozen interval artifact.
      columns=columns.filter(c=>rows.some(r=>c in r));
      const full=records.find(r=>r.stratum==='full'),reduced=records.find(r=>r.stratum==='reduced');
      const delta=rows.find(r=>r.comparison==='delta');
      const value=r=>key==='log_loss'?num(r[key]):pct(r[key]);
      html=`<div class="stats">${stat('Full '+metrics[key],value(full),recipeName('full'),true)}${stat('Reduced '+metrics[key],value(reduced),recipeName('reduced'))}${stat('Reduced minus full',num(delta?.estimate,4),'Paired comparison')}${stat('Held-out records',full.n.toLocaleString(),`${full.n_high} actual high-risk records`)}</div><section class="card"><div class="card-header"><div><h2>Estimates and uncertainty</h2><p>${metrics[key]} · ${key==='macro_f1'||key==='high_risk_recall'?'higher':'lower'} is better</p></div>${legend}</div>${table(rows,columns)}<p class="note">95% paired duplicate-group percentile intervals from 1,000 draws. Delta = reduced minus full. These intervals exclude model-selection and training uncertainty; [0, 0] for unobserved errors does not prove zero population error.</p></section>${matrices(records)}`;
    }else if(view==='calibration'){
      rows=await evidence('reliability');columns=['stratum','bin','n','n_high','mean_probability','observed_high_fraction'];
      const series=['full','reduced'].map(stratum=>({name:title(stratum),points:rows.filter(r=>r.stratum===stratum&&r.n>0).map(r=>({x:r.mean_probability,y:r.observed_high_fraction}))}));
      html=`<section class="card"><div class="card-header"><div><h2>Do probabilities match observed labels?</h2><p>Held-out reliability · high risk versus rest</p></div></div>${lineChart(series,{xLabel:'Mean predicted probability',yLabel:'Observed high-risk fraction',unit:true,diagonal:true})}<p class="note">Ten fixed bins; empty bins are omitted from the lines and retained in the table. Bin counts matter: small bins are noisy. No model is refitted here.</p>${table(rows,columns)}</section>`;
    }else if(view==='resources'){
      rows=await evidence('resources');columns=['stratum','bytes','median_ms','p95_ms'];
      html=`<div class="grid equal">${rows.map(r=>`<section class="card"><span class="badge">${title(r.stratum)} measurements</span><h2 class="spaced">${esc(recipeName(r.stratum))}</h2><div class="key-value"><span>Serialized pipeline</span><strong>${num(r.bytes/1e6,3)} MB</strong></div><div class="key-value"><span>Median inference</span><strong>${num(r.median_ms,2)} ms</strong></div><div class="key-value"><span>95th percentile</span><strong>${num(r.p95_ms,2)} ms</strong></div></section>`).join('')}</div><section class="card spaced"><h2>Computational footprint</h2><p class="small muted">Saved pipeline size and measured single-record preprocessing plus inference. Local Windows measurements, not a target-device benchmark.</p>${table(rows,columns)}</section>`;
    }else{
      const all=await evidence(view==='missingness'?'missingness':'tiers');
      if(token!==evidenceVersion||dataset!==state.dataset||state.view!=='evidence')return;
      if(reset){extras.innerHTML=control('model','Model family',[...new Set(all.map(r=>r.model))].sort(),'random_forest');$('#model').onchange=()=>updateResearch(false);}
      const model=$('#model').value;
      rows=all.filter(r=>r.model===model&&(view==='missingness'||(view==='tiers'?r.family==='tier':r.family!=='tier')));
      columns=(view==='missingness'?['mode','rate']:['scenario','feature_count']).concat([key+'_mean',key+'_std']);
      let chart='';
      if(view==='missingness'){
        const reference=rows.find(r=>r.mode==='none');
        const series=['validation_only','train_and_validation'].map(mode=>({name:mode==='validation_only'?'Validation only':'Training + validation',points:[...(reference?[{x:0,y:reference[key+'_mean']}]:[]),...rows.filter(r=>r.mode===mode).sort((a,b)=>a.rate-b.rate).map(r=>({x:r.rate,y:r[key+'_mean']}))]}));
        chart=lineChart(series,{xLabel:'Additional missingness probability',yLabel:metrics[key],unit:key!=='log_loss'});
      }else{
        const max=Math.max(...rows.map(r=>r[key+'_mean']),0.001);
        chart=`<div class="explain-bars">${rows.map(r=>`<div class="explain-row"><span>${esc(r.scenario)}</span><div class="bar-track"><div class="bar-fill" style="width:${Math.max(0,r[key+'_mean']/max*100)}%"></div></div><b>${num(r[key+'_mean'])}</b></div>`).join('')}</div>`;
      }
      html=`<section class="card"><div class="card-header"><div><h2>${view==='missingness'?'When measurements go missing':view==='tiers'?'Progressively fewer measurements':'Which measurement groups matter?'}</h2><p>${title(model)} · five development folds</p></div><span class="badge">Development only</span></div>${chart}<p class="note">Means and sample fold SD, not held-out scores or confidence intervals. ${view==='missingness'?'Seeds are averaged within folds. Both lines share the unmasked reference at zero; random masking does not reproduce real access mechanisms.':'The cohort and folds are fixed across scenarios. Removing a group retrains the model; it differs from permuting a fitted model.'}</p>${table(rows,columns)}</section>`;
    }
    if(token!==evidenceVersion||dataset!==state.dataset||state.view!=='evidence')return;
    activeRows=rows;activeColumns=columns;$('#evidence-content').innerHTML=html;$('#download').disabled=!rows.length;
  }catch(error){if(token===evidenceVersion&&state.view==='evidence')$('#evidence-content').innerHTML=errorBox(error);}
}
function explainPage() {
  return `${heading('UNDERSTAND THE MODEL','Model insights','Inspect measurement-group contributions across development folds.','Development evidence')}${tabs()}<div class="toolbar">${control('method','Explanation method',[['shap','Grouped SHAP'],['permutation','Permutation importance']],'shap')}</div><div id="explanation-content" aria-live="polite"></div>`;
}
let explanationVersion=0;
async function updateExplanation(){
  const token=++explanationVersion;const dataset=state.dataset,stratum=state.stratum,method=$('#method').value;
  $('#explanation-content').innerHTML='<div class="loading">Loading verified explanation summaries…</div>';
  try{
    const [rows,stability]=await Promise.all([api(`explanations/${dataset}/${stratum}/${method}`),evidence('stability')]);
    if(token!==explanationVersion||state.view!=='explain'||dataset!==state.dataset||stratum!==state.stratum)return;
    const maximum=Math.max(...rows.map(r=>Math.abs(r.mean)),0.001);
    $('#explanation-content').innerHTML=`<div class="grid"><section class="card"><div class="card-header"><div><h2>${method==='shap'?'Contribution to high-risk probability':'Performance dependence by group'}</h2><p>${esc(recipeName(stratum))} · ${stratum} measurements</p></div></div><div class="explain-bars">${rows.map(r=>`<div class="explain-row"><span>${esc(title(r.group))}</span><div class="bar-track"><div class="bar-fill" style="width:${Math.abs(r.mean)/maximum*100}%;background:${r.mean<0?'#b66a31':'#087c68'}"></div></div><b>${num(r.mean,4)}</b></div>`).join('')}</div><p class="note">${method==='shap'?'Mean absolute grouped Shapley attribution, measured in high-risk probability units.':'Mean macro-F1 drop after permuting a group. Negative values mean permutation improved the score; bar length shows magnitude.'}</p>${table(rows,['group','mean','std','folds'])}</section><section class="card"><h2>How to read this view</h2><div class="insight"><strong>Groups, not individual diagnoses</strong><p>Blood pressure is treated as a paired measurement group. These are summaries of the selected models, not explanations of the example entered in Prediction lab.</p></div><div class="insight"><strong>Variability is part of the evidence</strong><p>Background seeds or permutation repeats are averaged within each fold before computing the mean and sample fold SD. Correlations and small samples can change rankings.</p></div><div class="insight"><strong>Importance is not causality</strong><p>Use the development ablations alongside these results. A useful predictor is not proof that obtaining the measurement changes a clinical outcome.</p></div></section></div><section class="card spaced"><details><summary>Background stability details</summary>${table(stability.filter(r=>r.stratum===stratum),Object.keys(stability[0]||{}).filter(k=>!['dataset','stratum'].includes(k)))}</details></section>`;
  }catch(error){if(token===explanationVersion&&state.view==='explain')$('#explanation-content').innerHTML=errorBox(error);}
}
function guidePage(){return `${heading('FROM QUESTION TO DEMONSTRATION','A study of available measurements','A short route through the project for your presentation.')}<section class="card"><span class="eyebrow muted">RESEARCH QUESTION</span><h2 class="spaced">Can limited clinical measurements support accurate maternal-risk classification?</h2><p class="muted">Compare each dataset independently, keeping cohorts and folds fixed while measurement sets change. Read overall performance, missed high-risk cases, and false alarms together.</p></section><div class="steps"><section class="card"><span class="step-icon">◫</span><h2>Start with the evidence</h2><p>Choose Tanzania or Bangladesh. Compare full and reduced results on Overview. Explain why their class definitions differ.</p></section><section class="card"><span class="step-icon">⌁</span><h2>Run the synthetic example</h2><p>Open Prediction lab. Choose a recipe, run the example, then mark a measurement unavailable. The existing pipeline handles imputation.</p></section><section class="card"><span class="step-icon">◎</span><h2>Explain the trade-off</h2><p>Inspect confusion matrices, development tiers, and group importance. Distinguish class probabilities from explanations.</p></section></div><div class="grid equal"><section class="card"><h2>Study design</h2><div class="key-value"><span>Tanzania</span><strong>8,817 records · 2 classes</strong></div><div class="key-value"><span>Bangladesh</span><strong>6,058 eligible · 3 classes</strong></div><div class="key-value"><span>Development</span><strong>5 grouped folds</strong></div><div class="key-value"><span>Test uncertainty</span><strong>1,000 paired group draws</strong></div><p class="note">Tanzania’s full input set uses six selected first-visit measurements, not all 683 source columns. Later visits and outcomes are excluded. Duplicate grouping does not establish patient independence.</p></section><section class="card"><h2>Use the results accurately</h2><p class="small muted">Macro F1 balances classes; high-risk recall measures detection. High-to-low error is conditional on actual high-risk labels. Read class supports and low-risk errors too.</p><p class="small muted">Unresolved units stay on the source scale. Synthetic defaults are invented, not conversion guidance. The project predicts recorded labels; there is no external or prospective clinical validation.</p><p class="small muted">The dashboard performs no fitting, saves no entered measurements, and loads only the selected trusted model. Aggregate charts work without local model files.</p><a class="button primary" href="#predict">Try the workflow</a></section></div>`;}
async function render(){
  const id=++epoch;state.version++;evidenceVersion++;explanationVersion++;
  const route=location.hash.slice(1);state.view=names[route]?route:'overview';
  if(state.stratum==='glucose' && state.view!=='predict')state.stratum='reduced';
  $('#view-name').textContent=names[state.view];
  document.querySelectorAll('[data-view]').forEach(a=>{const current=a.dataset.view===state.view;a.classList.toggle('active',current);if(current)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current');});
  $('#main').innerHTML='<div class="loading">Loading research workspace…</div>';
  try{
    const html=state.view==='overview'?await overview():state.view==='predict'?predictionPage():state.view==='evidence'?researchPage():state.view==='explain'?explainPage():guidePage();
    if(id!==epoch)return;$('#main').innerHTML=html;
    if(state.view==='predict')bindPrediction();
    if(state.view==='evidence'){$('#evidence-view').onchange=()=>updateResearch();$('#metric').onchange=()=>updateResearch(false);$('#download').onclick=saveCSV;await updateResearch();}
    if(state.view==='explain'){bindTabs(render);$('#method').onchange=updateExplanation;await updateExplanation();}
  }catch(error){if(id===epoch)$('#main').innerHTML=heading('WORKSPACE','Evidence could not be loaded','Check that the local API is running and the checkout contains the matching artifacts.')+errorBox(error)+'<button class="button" id="retry">Try again</button>';if($('#retry'))$('#retry').onclick=render;}
}
$('#dataset').onchange=event=>{state.dataset=event.target.value;render();};
window.addEventListener('hashchange',render);
$('#present').onclick=()=>{const on=document.body.classList.toggle('presentation');$('#present').textContent=on?'Exit presentation':'Present';notify(on?'Presentation layout enabled. Press Escape to leave.':'Workspace navigation restored.');};
window.addEventListener('keydown',event=>{if(event.key==='Escape'&&document.body.classList.contains('presentation'))$('#present').click();});
try{state.context=await api('context');await render();}catch(error){$('#main').innerHTML=errorBox(error)+'<button class="button" id="reload">Reload workspace</button>';$('#reload').onclick=()=>location.reload();}
