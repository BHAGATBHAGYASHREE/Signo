const $ = id => document.getElementById(id)
const sliders = ['angle','scale','blur'].map($)
let current, pending, timer, serial = 0

function displayValues() {
  sliders.forEach((s,i) => s.previousElementSibling.value = s.value + ['°','%',' σ'][i])
}
function defaults() {
  sliders.forEach(s => s.value = s.defaultValue)
  displayValues()
}
function cancel() {
  clearTimeout(timer)
  pending?.abort()
  serial++
  $('busy').hidden = true
}
function percentage(p) {
  if (p>.999) return '&gt;99.9%'
  if (p<.001) return '&lt;0.1%'
  return (100*p).toFixed(1)+'%'
}
function showCard(card, title, image, result) {
  const best = result.top[0]
  card.innerHTML = `<div class="preview"><img alt="${title} traffic sign" src="${image}"><b>${title}</b></div>
  <h2>${result.uncertain ? 'Unclear or unsupported sign' : best.label}</h2>
  ${result.uncertain ? '<p class="warning">Low confidence or unfamiliar appearance. Try a clearer crop. These guesses may be wrong.</p>' : '<p>'+result.meaning+'</p>'}
  <small>Top 3 predictions</small>` +
  result.top.map(({label,confidence}) => `<div class="score"><span>${label}</span><b>${percentage(confidence)}</b></div>
  <meter aria-label="${label}" value="${confidence}" max="1"></meter>`).join('')
}
async function analyze(fresh=false) {
  cancel()
  const token = serial
  pending = new AbortController()
  $('busy').hidden = false
  $('error').textContent = ''
  const data = new FormData()
  data.set('image',current)
  data.set('new',fresh?'1':'0')
  sliders.forEach(s => data.set(s.id,s.id==='scale'?s.value/100:s.value))
  try {
    const response = await fetch('/predict',{method:'POST',body:data,signal:pending.signal})
    const r = await response.json()
    if(token!==serial) return
    if(!response.ok) throw Error(r.error)
    $('welcome').hidden = true
    $('work').hidden = false
    const a = r.original, b = r.changed
    const cards = document.querySelectorAll('article')
    showCard(cards[0],'Original',r.before,a)
    showCard(cards[1],'Transformed',r.after,b)
    const same = a.top[0].label===b.top[0].label
    const uncertain = a.uncertain || b.uncertain
    const delta = 100*(b.top[0].confidence-a.top[0].confidence)
    $('status').className = uncertain || !same ? 'warn':''
    $('status').textContent = (uncertain?'Uncertain · top guess '+(same?'unchanged':'changed'):same?'Prediction consistent':'Prediction changed')+
      ' · Top confidence '+(Math.abs(delta)<.05?'unchanged at 0.1 pp precision':(delta>0?'+':'')+delta.toFixed(1)+' pp')
    if(fresh) window.scrollTo(0,0)
  } catch(e) {
    if(token!==serial) return
    $('error').textContent = e.message || 'Prediction failed. Please retry.'
    if(!fresh) $('status').textContent = 'Update failed. Previous results shown.'
  } finally {
    if(token===serial) $('busy').hidden = true
  }
}
function upload(file) {
  if(!file) return
  cancel()
  if(file.size>12000000) {
    $('error').textContent = 'Choose an image under 12 MB.'
    return
  }
  current = file
  defaults()
  analyze(true)
}
$('file').onchange = e => {upload(e.target.files[0]); e.target.value=''}
$('drop').onclick = () => $('file').click()
$('drop').ondragover = e => {e.preventDefault(); $('drop').classList.add('over')}
$('drop').ondragleave = () => $('drop').classList.remove('over')
$('drop').ondrop = e => {e.preventDefault(); $('drop').ondragleave(); upload(e.dataTransfer.files[0])}
for(const [id,label] of [[14,'Stop'],[13,'Yield'],[38,'Keep right'],[12,'Priority road']]) {
  const button = document.createElement('button')
  button.innerHTML = `<img alt="Try ${label}" src="/static/${id}.png">`
  button.onclick = async () => upload(await (await fetch(button.firstChild.src)).blob())
  $('samples').append(button)
}
sliders.forEach(s => s.oninput = () => {
  displayValues()
  cancel()
  $('busy').hidden = false
  timer = setTimeout(analyze,180)
})
$('reset').onclick = () => {defaults(); analyze()}
$('another').onclick = () => {
  cancel()
  current = null
  $('work').hidden = true
  $('welcome').hidden = false
  $('error').textContent = ''
  document.querySelectorAll('article').forEach(c => c.replaceChildren())
}
