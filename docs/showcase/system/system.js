// Runtime for the archived launch. All clocks refer to the original submission.
;(() => {
  const d = g4Trace
  const get = id => document.getElementById(id)
  const text = (id, value) => {
    const target = get(id)
    if (target.textContent !== value) target.textContent = value
  }
  const last = (rows, t) => {
    for (let i=rows.length-1;i>=0;i--) if (rows[i][0] <= t) return rows[i]
  }
  const fmt = n => n.toLocaleString('en-US')
  const pad = n => String(n).padStart(2,'0')
  const clock = t => {
    const ds = Math.round(t*10)
    return `${pad(Math.floor(ds/600))}:${pad(Math.floor(ds/10)%60)}.${ds%10}`
  }
  const marks = {vm:d.vm, experts:d.experts, first:d.first, local:d.local, decode:d.prompt+145.1}
  let totalMicros = 0
  const arrivals = d.intervals.map(gap => totalMicros += gap)
  function count(t) {
    // Both sides of the five-second window must use the actual client
    // timestamp, including the last partial second at the end of the clip.
    const micros = Math.round((t-d.prompt)*1e6)
    let lo = 0, hi = arrivals.length
    while (lo < hi) {
      const mid = (lo + hi) >> 1
      if (arrivals[mid] <= micros) lo = mid + 1
      else hi = mid
    }
    return lo
  }
  const rate = t => {
    const elapsed = t - d.prompt
    return elapsed <= 0 ? 0 : (count(t) - count(t - 5)) / Math.min(5, elapsed)
  }
  const full = n => (n/1e9).toFixed(1)
  const slider = get('scrub')
  const toggle = get('play')
  const steps = document.querySelectorAll('[data-point]')
  const speeds = document.querySelectorAll('[data-speed]')
  const reduce = matchMedia('(prefers-reduced-motion: reduce)')
  slider.max = Math.ceil(d.end*1000)/1000
  let t = d.end, speed = 16, selected = '', running = false, previous, motion = 0
  let compact, clip, cursor

  function message() {
    if (t < d.vm) return ['Requesting a Spot VM','The prompt is waiting. Compute Engine provisions the G4 from the saved image.']
    if (t < d.boot) return ['The VM is running','The creation call returned at 21.22 s. The guest has not reported its first event yet.']
    if (t < d.download) return ['Preparing the guest','Networking, GPU initialization and the four local drives come online.']
    if (t < d.experts) return ['Opening the model','The loader reads the model index and brings up the server while downloads begin.']
    if (t < d.resident) return ['Streaming 15,360 experts','FMX1 packets move to RAM and VRAM while the loader prepares the other weights.']
    if (t < d.ready) return ['Experts in memory','All expert ranges arrived. The loader reported zero bytes of expert spill to disk.']
    if (t < d.first) return ['The model is ready','The client sends its first request at 59.23 s. What is 17 + 25?']
    if (t < d.prompt+19) return ['First answer at 60.80 s','The answer was 42. A longer request follows while Engram downloads.']
    if (t < d.flush) return ['Answering during the download',`${fmt(count(t))} tokens delivered. The loader can use cached rows, local reads and Cloud Storage.`]
    if (t < d.local) return ['Engram flushed to NVMe','The table is complete. The client is waiting for confirmation from the guest.']
    if (t < d.end) return ['Engram is local',`${fmt(count(t))} tokens delivered. Missing rows can now come directly from local NVMe.`]
    const replaySecs = Math.round(d.end / speed)
    return ['First answer at 60.80 s · 4,947 tokens delivered',`Press Replay (${replaySecs}s) to watch the whole launch, or click any component to inspect it.`]
  }

  function paint() {
    const [,ram,vram] = last(d.memory,t) || []
    const written = last(d.writes,t)?.[1] ?? 0
    const [,remote,local] = last(d.reads,t) || [0,0,0]
    const loading = t >= d.download && t < d.flush
    const streaming = t >= d.experts && t < d.resident
    const active = t >= d.ready
    const ready = t >= d.resident
    const hasTable = t >= d.flush
    const responding = t >= d.prompt
    const percent = Math.floor(100*written/d.table)
    const paths = []
    if (t < d.vm) paths.push('create')
    else if (t < d.download) paths.push('boot')
    if (loading) paths.push('cloud','ingress','cache')
    if (t >= d.engine) paths.push('memory','gddr')
    if (streaming || active) paths.push('bus','upload')
    if (active && (local || hasTable)) paths.push('rows')
    cutaway.show({
      image:true, disk:t >= d.vm, storage:loading, network:t >= d.network,
      cpu:t >= d.boot, ram:t >= d.boot, gpu:t >= d.gpu, vram:t >= d.gpu, nvme:t >= d.scratch
    }, {
      image:compact?'80 GB boot disk':'Linux + CUDA',
      disk:t < d.vm?'Provisioning':'System volume',
      storage:hasTable?'Engram complete':loading?'Reading ranges':'FMX1 + Engram',
      network:t<d.network?'Waiting':t<d.download?'Online':remote?`${fmt(remote)} remote rows`:'Model transfer',
      cpu:'48 vCPUs · 24 cores',
      ram:ready?'10,144 experts':streaming?'Loading experts':'Host memory',
      gpu:t<d.gpu?'Blackwell':active?'DSpark 8':'GPU ready',
      vram:ready?'5,216 experts':streaming?'Loading experts':'Device memory',
      nvme:hasTable?'Engram · 100%':t>=d.engram?`Engram · ${percent}%`:'RAID 0 · 1,500 GiB'
    }, paths,selected,written/d.table)
    const details = {
      image:['Remote boot image','Compute Engine uses the 1221m dev image for the 80 GB boot disk. The weights live separately.'],
      disk:['Boot Hyperdisk','The 80 GB boot volume carries Linux and Basalt. The local four-drive stripe is separate.'],
      storage:['Regional Cloud Storage',ready?'The expert stream delivered 174.04 GB to the host and 85.62 GB for the GPU.':'The loader reads the FMX1 archive and native model ranges from storage in Iowa.'],
      network:['Network · gVNIC',remote?`Engram misses so far: ${fmt(remote)} remote rows and ${fmt(local)} local rows. Counting stops at direct handoff.`:'The guest uses a virtual network interface to fetch weights and missing Engram rows.'],
      cpu:['AMD EPYC 9B45','Three groups of eight cores run host experts and coordinate GPU work. Each core exposes two threads.'],
      ram:['Host RAM',ready?'10,144 expert packets live in RAM. The CPU can compute here, or weights can cross PCIe.':'The host holds compact experts, pinned transfer buffers and a cache of frequently used Engram rows.'],
      gpu:['RTX PRO 6000 Blackwell','One GPU runs attention, verifies draft tokens and combines expert results over PCIe 5 ×16.'],
      vram:['GPU memory',ready?'5,216 of 15,360 expert packets are on the card. Other weights, the KV cache and working buffers share VRAM.':'The GPU reserves memory before packet transfers finish. Free memory can drop ahead of the download.'],
      nvme:['Local NVMe · RAID 0',t<d.engram?'Four 375 GiB devices hold scratch data, dense weights and the Engram table.':`${full(written)} of 202.8 GB of Engram written. The loader reports no expert spill to disk.`]
    }
    const [title,subtitle] = selected ? details[selected] : message()
    text('phase',title)
    text('action',subtitle)
    get('dismiss').hidden = !selected
    text('host',ram==null?'—':ram.toFixed(1))
    text('device',vram==null?'—':vram.toFixed(1))
    text('written',t<d.engram?'—':full(written))
    text('rate',responding?rate(t).toFixed(1):'—')
    text('elapsed',clock(t))
    slider.value = t
    slider.setAttribute('aria-valuetext',`${t.toFixed(2)} seconds since submission`)
    const key = Object.keys(marks).reverse().find(k=>t>=marks[k])
    for (const b of steps) {
      if (b.dataset.point===key) b.setAttribute('aria-current','step')
      else b.removeAttribute('aria-current')
    }
    text('play',running?'Pause':t>=d.end?`Replay (${Math.round(d.end/speed)}s)`:'Play')
    toggle.classList.toggle('playing',running)
    const progress = 100*t/d.end
    clip.setAttribute('width',progress+'%')
    cursor.setAttribute('x1',progress+'%')
    cursor.setAttribute('x2',progress+'%')
  }

  function graph() {
    const svg=get('graph')
    const {width:w,height:h}=svg.getBoundingClientRect()
    const base=h-8, range=h-32
    const x=s=>s*w/d.end
    const y=s=>base-range*Math.min(150,rate(s))/150
    const points=[]
    for(let i=0;i<d.end*5;i++) {
      const s=i/5
      points.push(`${x(s).toFixed(1)},${y(s).toFixed(1)}`)
    }
    const graphLine=`M${points.join('L')}L${w},${y(d.end).toFixed(1)}`
    const events=[[d.vm,'VM'],[d.experts,'FMX1'],[d.first,'First answer'],[d.local,'SSD ready']]
    if (w<700) events.splice(1,1)
    if (w<360) events.shift()
    svg.innerHTML=`<defs>
        <linearGradient id="wash" x1="0" x2="0" y1="0" y2="1">
          <stop offset="0" stop-color="#ff994c" stop-opacity=".42"/>
          <stop offset="1" stop-color="#ff994c" stop-opacity=".03"/>
        </linearGradient>
        <clipPath id="progress"><rect id="played" height="100%"/></clipPath>
      </defs>
      <path d="M0 ${base}H${w} M0 ${base-range*.5}H${w} M0 ${base-range}H${w}" stroke="#1b2b39" fill="none"/>
      ${events.map(([at])=>`<path d="M${x(at)} 23V${h-3}" stroke="${at===d.local?'#62cdb2':'#476071'}" stroke-dasharray="3 4"/>`).join('')}
      <path d="${graphLine}" stroke="#486076" fill="none" stroke-width="1.7"/>
      <g clip-path="url(#progress)">
        <path d="${graphLine}V${base}H0Z" fill="url(#wash)"/>
        <path d="${graphLine}" stroke="#ff9854" stroke-width="2.4" fill="none" stroke-linejoin="round"/>
      </g>
      <line id="cursor" stroke="#f1fafc" stroke-width="2.4" y1="20" y2="${h-2}"/>`
    document.querySelector('.legend').innerHTML=events.map(([at,name])=>
      `<span style="left:${Math.min(w-36,x(at))}px">${name}</span>`).join('')
    clip=get('played')
    cursor=get('cursor')
  }

  function tick(now) {
    if (!running) return
    const dt=(now-previous)/1000
    if (dt>=.03) {
      previous=now
      t=Math.min(d.end,t+dt*speed)
      motion+=dt
      if (t===d.end) running=false
      paint()
      if (!reduce.matches) cutaway.flow(motion)
    }
    if (running) requestAnimationFrame(tick)
  }
  function stopAt(time,component='') {
    running=false
    t=time
    selected=component
    paint()
  }
  toggle.addEventListener('click',()=>{
    if (running) return stopAt(t)
    if (t>=d.end) t=0
    selected=''
    running=true
    previous=performance.now()
    paint()
    requestAnimationFrame(tick)
  })
  slider.addEventListener('input',()=>stopAt(Math.min(slider.valueAsNumber,d.end),selected))
  slider.addEventListener('keydown',event=>{
    if (event.key!=='ArrowLeft' && event.key!=='ArrowRight' && event.key!=='ArrowUp' && event.key!=='ArrowDown') return
    event.preventDefault()
    const delta = event.shiftKey?10:1
    const forward = event.key==='ArrowRight' || event.key==='ArrowUp'
    stopAt(Math.min(d.end,Math.max(0,t+(forward?delta:-delta))),selected)
  })
  for (const b of steps) b.onclick=()=>stopAt(marks[b.dataset.point])
  for (const b of speeds) b.onclick=()=>{
    speed=Number(b.dataset.speed)
    for (const option of speeds) option.setAttribute('aria-pressed',String(b===option))
    paint()
  }
  get('dismiss').onclick=()=>stopAt(t)
  document.addEventListener('keydown',event=>{
    if(event.key==='Escape' && selected) stopAt(t)
  })
  function layout() {
    const small=document.querySelector('main').clientWidth<=960
    if (small!==compact) {
      compact=small
      if (compact && selected==='disk') selected='image'
      const controls = document.querySelector('.transport')
      if (small) get('board').before(controls)
      else document.querySelector('.history').after(controls)
      cutaway.build(compact,id=>stopAt(t,id===selected?'':id))
    }
    graph()
    paint()
  }
  layout()
  new ResizeObserver(layout).observe(document.querySelector('.machine'))
})()
