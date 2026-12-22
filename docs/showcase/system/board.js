// A logical view of the guest. The drawings are schematic, not package layouts.
const cutaway = (() => {
  const ice = '#8ed6ff', gold = '#ff994f', mint = '#79e9c4', violet = '#b7acf9'
  const circuit = document.querySelector('#circuit')
  const labels = document.querySelector('#components')
  const parts = [
    // key, label, specification, color, desktop x/y/width, narrow column/row
    ['image','Remote image','Basalt · 1221m',violet,128,147,216,0,0],
    ['disk','Boot disk','80 GB Hyperdisk',violet,395,147,206],
    ['storage','Cloud Storage','Model files',ice,128,361,216,1,0],
    ['network','Network','Google gVNIC',ice,395,361,206,1,1],
    ['cpu','CPU','AMD EPYC 9B45',gold,666,147,250,0,1],
    ['ram','RAM','176.9 GiB DDR5',ice,666,361,250,0,2],
    ['gpu','GPU','RTX PRO 6000',gold,1211,147,302,0,3],
    ['vram','VRAM','95.6 GiB GDDR7',ice,1211,361,302,1,3],
    ['nvme','Local NVMe','4 × 375 GiB',mint,933,361,212,1,2],
  ]
  const many = (n, fn) => Array.from({length:n}, (_,i) => fn(i)).join('')
  const rect = (x,y,w,h,fill,r=0,edge='none',sw=1) =>
    `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${fill}" stroke="${edge}" stroke-width="${sw}"/>`
  const path = (d,stroke,w=1,fill='none',extra='') =>
    `<path d="${d}" fill="${fill}" stroke="${stroke}" stroke-width="${w}" ${extra}/>`
  const circle = (x,y,r,fill,edge='none') => `<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}" stroke="${edge}"/>`
  const move = (x,y,contents) => `<g transform="translate(${x} ${y})">${contents}</g>`
  const gradient = (name,colors) =>
    `<linearGradient id="${name}" x2="1" y2="1">${colors.split(' ').map((stop,i,all) =>
      `<stop offset="${i/(all.length-1)}" stop-color="${stop}"/>`).join('')}</linearGradient>`
  const defs = `<defs>
    ${gradient('pcb','#1a2a36 #101d27 #12222e #0e1b24')}
    ${gradient('substrate','#346170 #183c48 #102d35')}
    ${gradient('rim','#cfdeea #6c8499 #dfebf0 #849eb4')}
    ${gradient('steel','#688293 #35495e #7a98ad #293f50')}
    ${gradient('dark','#39495b #14212f #202d3b')}
    ${gradient('gold','#ffe6a6 #ac6435 #f3b662')}
    ${gradient('lid','#8c9bbb #384768 #647897 #2e3856')}
    ${gradient('glass','#357ba2 #184350 #0b2233 #25465e')}
    ${gradient('silicon','#431f14 #99432a #441e17')}
    ${gradient('ember','#ffdf8c #ff8a37 #df4a24')}
    ${gradient('flash','#114d51 #238576 #133e45')}
    ${gradient('ram','#275572 #1b3846 #21536a')}
    <pattern id="grid" width="13" height="13" patternUnits="userSpaceOnUse">
      <circle cx="1" cy="1" r=".72" fill="#7097a9" opacity=".22"/>
    </pattern>
    <pattern id="pins" width="5.6" height="5.6" patternUnits="userSpaceOnUse">
      <circle cx="2.8" cy="2.8" r="1.25" fill="#dfab68"/>
    </pattern>
    <pattern id="logic" width="8" height="8" patternUnits="userSpaceOnUse">
      <path d="M1 1H7V7H1Z M3 2V6 M5 2V6" fill="none" stroke="#fdd592" stroke-width=".58"/>
    </pattern>
    <pattern id="dots" width="4" height="4" patternUnits="userSpaceOnUse">
      <path d="M0 1H3M0 3H3" stroke="#72dbfc" stroke-width=".45"/>
    </pattern>
    <filter id="aura" x="-80%" y="-80%" width="260%" height="260%">
      <feGaussianBlur stdDeviation="3"/>
    </filter>
    <radialGradient id="pulse">
      <stop offset="0" stop-color="#ffad46" stop-opacity=".8"/>
      <stop offset="1" stop-color="#f17c2a" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="shadow">
      <stop offset="0" stop-color="#010307" stop-opacity=".94"/>
      <stop offset=".76" stop-color="#010307" stop-opacity=".68"/>
      <stop offset="1" stop-color="#010307" stop-opacity="0"/>
    </radialGradient>
  </defs>`
  const paint = name => name.startsWith('#') ? name : `url(#${name})`
  // Local coordinates on a common oblique plane. The front and right faces
  // are extruded downwards in screen space, independent of the footprint.
  const plane = (height, contents) => `<g transform="matrix(1 .22 -.54 .585 0 ${-height})">${contents}</g>`
  function slab(x,y,w,h,z,depth,top,edge='#78909d',side='#15222c') {
    const dx = +(.54 * depth / .7038).toFixed(2), dy = +(depth / .7038).toFixed(2)
    const faces = `M${x} ${y+h}l${dx} ${dy}h${w}v-${h}l-${dx} -${dy}v${h}z`
    return plane(z, path(faces,'#070e15',.9,side)
      + path(`M${x+w} ${y}v${h}l${dx} ${dy}v-${h}z`,'none',0,'#0006')
      + rect(x,y,w,h,paint(top),1.6,edge,1.1))
  }
  const bolts = (w,h) => [-1,1].map(s => [-1,1].map(v =>
    circle(s*w,v*h,3.8,'#0e1b24','#90a5b7') + circle(s*w,v*h,1.4,'#697c89')).join('')).join('')
  const led = (x,y,color) => `<g class="lit">${circle(x,y,5,color).replace('/>',' filter="url(#aura)"/>')}${circle(x,y,2.1,color)}</g>`
  const chip = (x,y,w,h,z,face='dark') => slab(x,y,w,h,z,3,face,'#54697a','#091119')
    + plane(z,rect(x+3,y+3,w-6,h-6,'url(#dots)',0)+circle(x+3,y+h-3,.9,ice))
  function socket(w,h) {
    return plane(-5, rect(-w*.8,-h*.8,1.65*w,1.72*h,'url(#shadow)'))
      + slab(-w/2,-h/2,w,h,0,6,'steel')
      + slab(-w/2+4,-h/2+4,w-8,h-8,3,4,'substrate','#4c7a86')
      + plane(3,rect(6-w/2,6-h/2,w-12,h-12,'url(#pins)')+bolts(w/2-9,h/2-9))
      + slab(14-w/2,10-h/2,w-28,h-20,8,5,'rim','#c9deeb','#596579')
      + slab(18-w/2,14-h/2,w-36,h-28,10,2,'dark')
  }

  function cpu() {
    // Three groups of eight cores are exposed by this guest.
    return socket(154,119)
      + many(3,i => {
        const x=i*36-52
        return slab(x,-37,32,55,14,4,'silicon','#e89c53')
          + plane(14, many(8,k => {
            const a=x+2+(k%2)*14, b=-34+Math.floor(k/2)*12.6
            return rect(a,b,12,11,'#cc703c',1) + rect(a+1,b+1,10,9,'url(#logic)')
              + `<g class="lit">${rect(a+2,b+2,8,7,'#ffc177',.5)}${rect(a+2,b+2,8,7,'url(#logic)')}</g>`
          }))
      })
      + chip(-46,23,92,15,13,'glass')
      + plane(12, many(12,i=>rect(-54+i*9.3,-43,6,2,'#b9d1da')))
  }
  function gpu() {
    const tiles = many(2,row => many(8,i => {
      const x=-70+i*17.8,y=row*36-34
      return rect(x,y,15.2,32,'#99532b',1.2) + rect(x+1.5,y+2,12.2,28,'url(#logic)')
        + `<g class="lit">${rect(x+2,y+2,11,28,'url(#ember)',1)}${rect(x+2,y+2,11,28,'url(#logic)')}</g>`
    }))
    return socket(200,121)
      + slab(-76,-39,152,78,14,4,'silicon','#e29e57')
      + plane(14,tiles+rect(-39,-30,78,60,'url(#pulse)'))
      + slab(-27,-22,54,44,17,3,'dark','#ffba7d')
      + plane(17,many(7,i => {
        const x=i?15.7*Math.cos(i*Math.PI/3):0,y=i?15.7*Math.sin(i*Math.PI/3):0
        return path(`M${x} ${y-8.5}l7.3 4.25v8.5l-7.3 4.25l-7.3 -4.25v-8.5z`,'#231a18',.6,i?'#6d5853':'url(#ember)')
      }))
      + plane(11, many(2,k=>many(14,i=>rect(-76+i*11,k?41:-44,8,3,'#9bafbf'))))
  }
  function ram() {
    // Standing modules, drawn as a bank. Capacity is the Linux reading.
    return plane(-3,rect(-119,-86,238,200,'url(#shadow)'))
      + many(4,i=>{
        const y=-21+i*22
        const stick = rect(-89,-53,178,53,'url(#ram)',2,'#67acc6')
          + rect(-84,-4,168,4,'url(#gold)')
          + many(32,k=>rect(k*5.2-82,-4,1,4,'#302b25'))
          + many(8,k=>{
            const x=-81+k*20.8
            return rect(x,-44,16,30,'#091625',1.5,'#4e707e')
              + rect(x+2,-41,12,24,'url(#dots)')
              + rect(x+3,-11,6,1.5,'#96ccdf')
          })
          + path('M-87 -51H86','#99d3e2',1.4)
          + `<g class="lit">${path('M-81 -48H81',ice,1.7)}</g>`
        return slab(-96,y,192,9,1,4,'steel')
          + `<g transform="matrix(1 .22 0 1 ${-.54*(y+4)} ${.585*(y+4)})">${stick}</g>`
          + plane(8,rect(-97,y-2,8,13,'#8299a8')+rect(89,y-2,8,13,'#8299a8'))
      })
  }
  function vram() {
    return plane(-5,rect(-141,-86,282,172,'url(#shadow)'))
      + slab(-103,-50,206,100,2,6,'substrate','#557981')
      + plane(2,rect(-100,-47,200,94,'url(#pins)'))
      + many(2,i=>many(6,j=>{
        const x=j*33-96,y=i*46-43
        return chip(x,y,27,40,9,'glass')+plane(9,
          rect(x+3,y+4,21,32,'#0b1824',1.5)
          + rect(x+5,y+6,17,23,'url(#dots)')
          + `<g class="lit">${rect(x+5,y+31,14,2,'#74caff')}</g>`)
      }))
  }
  function nvme() {
    return plane(-3,rect(-110,-90,220,180,'url(#shadow)'))
      + many(4,i=>{
        const x=i*38-73
        return slab(x,-64,32,128,4,4,'flash','#5aa195')
          + plane(4,circle(x+16,-57,4,'#122430','#badac9')+rect(x+2,56,28,8,'url(#gold)')
            +many(8,k=>rect(x+4+k*3,56,1,8,'#4d4438')))
          + chip(x+5,-46,22,44,8)+chip(x+5,3,22,27,8)
          + plane(9,`<rect class="fill" x="${x+8}" width="16" fill="#6df9c0" opacity=".8"/>`)
          + plane(8,rect(x+6,36,19,14,'#153734',1)+led(x+16,43,mint))
      })
  }

  function network() {
    return plane(-5,rect(-100,-85,200,170,'url(#shadow)'))
      + slab(-67,-50,134,100,5,5,'substrate','#468999')
      + plane(5,rect(-41,45,95,11,'url(#gold)')+many(27,i=>rect(-39+3.4*i,45,.8,11,'#54392a'))
          +many(12,i=>path(`M-49 ${-34+i*6}h36l12 ${3-i*.5}h48`,'#57aab6',1.2)))
      + chip(1,-32,45,52,15,'glass')
      + plane(16,rect(5,-26,37,39,'url(#dots)')+many(4,i=>led(7+10*i,32,ice)))
      + many(2,i=>{
        const y=-44+i*43
        return slab(-78,y,56,36,26,21,'rim','#b0c9d4','#465361')
          + plane(26,rect(-72,y+5,37,26,'#314450',2)
            + many(5,j=>rect(-67+j*6,y+9,3,18,'#8da9bd',.5))
            +led(-29,y+8,mint))
      })
  }
  function disk() {
    return plane(-4,rect(-105,-80,210,160,'url(#shadow)'))
      + slab(-64,-46,128,92,9,13,'steel','#91a9c2','#485665')
      + slab(-61,-43,122,86,13,4,'lid','#a7b3c9')
      + plane(13,bolts(54,36)+rect(-43,-32,86,64,'#17243a',3,'#9b95c1')
        + many(12,i=>rect(-31+5*i,-22,2+(i*3%2),14,'#827db0'))
        + many(3,i=>rect(-31,5+i*6,63-i*8,2,'#aaacd8'))
        +led(30,18,violet))
  }
  function imageStack() {
    return plane(-10,rect(-105,-80,210,180,'url(#shadow)'))
      + many(3,i=>{
        const z=15*i-4
        return slab(-61,-42,122,84,z,8,'lid','#b4b1df','#433e66')
          + plane(z,many(5,k=>rect(-50+10*k,33,7,3,violet)))
      })
      + plane(27,rect(-51,-32,102,64,'#192335',3,'#b3b0da')
          +rect(-43,-23,86,7,'#645891',1)
          +path('M-34 -6l11 9 -11 9 M-17 13H-2',violet,3)
          +path('M9 -4H36M9 5H27M9 14H33','#637297',3)
          +led(38,23,violet))
  }
  function storage() {
    return `<ellipse rx="101" ry="30" cy="33" fill="url(#shadow)"/>`
      + many(3,i=>move(0,16-i*28,
        path('M-64 0v19a64 19 0 0 0 128 0V0Z','#48768a',1,'url(#glass)')
        +`<ellipse rx="64" ry="19" fill="url(#steel)" stroke="#80b7ce"/>
          <ellipse rx="54" ry="14" fill="url(#glass)" stroke="#688ca3"/>`
        +path('M-56 14Q-41 24 -13 25','#75b7d3',1.7)
        +many(3,k=>led(29+8*k,26-k*1.9,k?ice:mint))))
  }
  const makers = {image:imageStack, disk, storage, network, cpu, ram, gpu, vram, nvme}

  // Keep the drawing and presentation labels independent so labels stay
  // level in both projections. The boot disk shares the image label on phones.
  const routes = {
    create: ['image','disk',violet,'M212 140H313','M53 138H29V260H55V355H80'],
    boot: ['disk','cpu',violet,'M470 140H578',''],
    cloud: ['storage','network',ice,'M192 357H320','M480 138H528V358H489'],
    ingress: ['network','ram',ice,'M449 357H595','M356 353H314L290 377V498L246 542H205'],
    bus: ['cpu','gpu',gold,'M760 146H1122','M79 352H19V791H84'],
    upload: ['ram','gpu',gold,'M727 344H801L848 297V194L896 146H1122','M86 581H33V806H85'],
    memory: ['cpu','ram',ice,'M595 159H536L515 180V324L539 348H594','M83 368H33V562H83'],
    // The guest downloader reads into host buffers before writing the stripe.
    cache: ['ram','nvme',mint,'M729 385H875','M204 595H370'],
    rows: ['nvme','ram',mint,'M889 363H731','M363 567H201'],
    gddr: ['gpu','vram',ice,'M1102 159H1081L1051 189V325L1081 355H1103','M251 797H318'],
  }
  function screw(x,y) {
    return move(x,y,circle(0,0,6,'#08101a','#31455a')
      +circle(0,0,3.8,'#475866')+path('M-2.2 2.2L2.2 -2.2','#0c1825',1.8))
  }
  function pcb(narrow) {
    const x=narrow?10:265,y=narrow?222:10,w=narrow?540:1150,h=narrow?658:444
    const cut = `M18 0H${w-18}l18 18V${h-18}l-18 18H18L0 ${h-18}V18Z`
    const vias = many(4,i=>many(narrow?18:32,j=>{
        const a=i%2? w-34:30,b=i>1? h-8:12
      return circle(a+(i%2?-1:1)*j*4.4,b,1.05,'#395464')
    }))
    const corners = screw(16,16)+screw(w-16,16)+screw(16,h-16)+screw(w-16,h-16)
    const details = narrow?'':many(4,i=>{
      const pos=[8,201,550,748][i]
      return move(pos,0,many(6,k=>path(`M${k*6+39} 74l-31 31v47l21 21v49l-18 18v41`,'#2b424e',.9))
          + many(5,k=>move(12+4*(k%2),173+k*8,rect(0,0,9,4,'#1b2b32',.5,'#5a6c76',.5))))
    })
    return move(x,y,move(0,5,path(cut,'#293746',1,'#0c1822'))
      +path(cut,'#445868',1.3,'url(#pcb)')+path(cut,'none',0,'url(#grid)')
      +`<g opacity=".48">${details}</g>`+vias+corners)
  }
  function routing(narrow) {
    return Object.entries(routes).map(([id,[, ,color,wide,small]])=>{
      const d=narrow?small:wide
      if (!d) return ''
      const dotted = id==='create'||id==='boot'
      const horizontal = ['bus','ingress','rows','cloud'].includes(id)
      const stripes = horizontal ? [-7,7] : []
      return `<g data-path="${id}" stroke-linejoin="round" stroke-linecap="round">
        ${stripes.map(dy=>move(0,dy,path(d,'#41647b',.9))).join('')}
        ${path(d,'#080e15',6)}
        ${path(d,color,1.8,'none',`opacity=".44" ${dotted?'stroke-dasharray="3 6"':''}`)}
        <g class="traffic">
          ${path(d,color,7,'none','opacity=".16"')}
          ${path(d,color,1.4)}
          ${path(d,'#fffada',3.3,'none','stroke-dasharray="6 39" class="charge"')}
        </g>
      </g>`
    }).join('')
  }
  const headline = `<g text-anchor="middle" font-size="14" font-weight="550" fill="#ffb57d">
    <text x="924" y="115">PCIe 5 ×16</text>
    <path d="M892 168l-7 4 7 4m-7-4h78l-7-4m7 4-7 4" stroke="#d89152" fill="none" stroke-width="1.5"/>
  </g>`
  let nodes, links, drives
  function build(narrow, select) {
    const w=narrow?560:1440,h=narrow?884:464
    circuit.setAttribute('viewBox',`0 0 ${w} ${h}`)
    labels.replaceChildren()
    const art = parts.map(([id,name,spec,color,wideX,wideY,width,column,row])=>{
      if (narrow && id==='disk') return ''
      const x=narrow?144+column*272:wideX,y=narrow?141+row*218:wideY
      const scale=narrow ? (['gpu','vram','ram'].includes(id) ? .76 : .85) : id==='ram' ? .85 : 1
      const center=y+(id==='ram'?8:0)
      const button = document.createElement('button')
      button.type='button'
      button.className='component'
      button.dataset.key=id
      button.setAttribute('aria-pressed','false')
      button.style.cssText=`--hue:${color};left:${100*x/w}%;top:${100*(y-116)/h}%;width:${100*(narrow?242:width)/w}%;height:${100*195/h}%`
      button.innerHTML=`<span class="name">${name}</span><span class="spec">${spec}</span><span class="reading"></span>`
      button.onclick=()=>select(id)
      labels.append(button)
      return `<g class="part" id="part-${id}" transform="translate(${x} ${center}) scale(${scale})">${makers[id]()}</g>`
    }).join('')
    circuit.innerHTML=defs+pcb(narrow)+routing(narrow)+(narrow?'':headline)+art
    drives=circuit.querySelectorAll('.fill')
    nodes=Array.from(labels.children,button=>{
      const id=button.dataset.key
      return {id, button, drawing:document.getElementById('part-'+id), reading:button.querySelector('.reading')}
    })
    links=Array.from(circuit.querySelectorAll('[data-path]'),group=>{
      const id=group.dataset.path
      return {id, from:routes[id][0], to:routes[id][1], group, traffic:group.querySelector('.traffic'), charge:group.querySelector('.charge')}
    })
  }
  function show(available, readings, active, selected, fill) {
    for (const drive of drives) {
      drive.setAttribute('y',-6-36*fill)
      drive.setAttribute('height',36*fill)
    }
    for (const {id,button,drawing,reading} of nodes) {
      const current=id===selected
      button.setAttribute('aria-pressed',String(current))
      button.classList.toggle('active',available[id])
      drawing.classList.toggle('on',available[id])
      if (reading.textContent!==readings[id]) reading.textContent=readings[id]
    }
    for (const {id,from,to,group,traffic} of links) {
      const show=active.includes(id)
      traffic.style.visibility=show?'visible':'hidden'
      group.style.opacity=(!selected||from===selected||to===selected)?'1':'.22'
    }
  }
  function flow(seconds) {
    for (const {id,charge} of links) {
      charge.setAttribute('stroke-dashoffset',(-seconds*(id==='bus'?64:48))%45)
    }
  }
  return {build,show,flow}
})()
