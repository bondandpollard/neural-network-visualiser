/* Stage 3: a perspective-projected, rotatable 3D view of real calculation traces.
   No training state is mutated. Canvas 2D draws projected 3D geometry. */
(function (root) {
  'use strict';
  const BLUE='#58c9ff', AMBER='#ffc078', GREEN='#85edc0', VIOLET='#d5b6ff';
  const names={input1:'Input 1',input2:'Input 2',hidden1:'Hidden 1',hidden2:'Hidden 2',output:'Output'};
  const fmt=n=>n===undefined||n===null?'—':(Math.abs(n)>=1000||(n!==0&&Math.abs(n)<.001)?n.toExponential(3):n.toFixed(3));
  const detailFmt=n=>n===undefined||n===null?'—':Number(n).toPrecision(9);
  const clamp=(v,a,b)=>Math.min(b,Math.max(a,v));
  const mix=(a,b,t)=>a+(b-a)*t;
  const smooth=t=>t*t*(3-2*t);
  function geometry(mode){
    const hidden=mode==='hidden-xor';
    const nodes={input1:[-2,-.95,-.35],input2:[-2,.95,.35]};
    if(hidden)Object.assign(nodes,{hidden1:[0,-.95,.45],hidden2:[0,.95,-.45]});
    nodes.output=[2,0,0];
    const edges=(hidden?[
      ['input1','hidden1','weight1'],['input2','hidden1','weight2'],
      ['input1','hidden2','weight1'],['input2','hidden2','weight2'],
      ['hidden1','output','weight1'],['hidden2','output','weight2']
    ]:[['input1','output','weight1'],['input2','output','weight2']]).map(([source,destination,key])=>({source,destination,key,id:`${source}:${destination}`,layer:source.startsWith('input')?0:1}));
    return {nodes,edges};
  }
  // Model coordinates are fixed. Only the camera rotates or zooms.
  function project(point,camera,width,height){
    const [x,y,z]=point, cy=Math.cos(camera.yaw),sy=Math.sin(camera.yaw),cp=Math.cos(camera.pitch),sp=Math.sin(camera.pitch);
    const rx=x*cy+z*sy, rz=-x*sy+z*cy, ry=y*cp-rz*sp, depth=y*sp+rz*cp;
    const perspective=8/(8-depth), scale=Math.min(width/6.4,height/4.1)*camera.zoom*perspective;
    return {x:width/2+rx*scale,y:height/2+ry*scale,depth,scale};
  }
  // These are the actual values represented by pulses. The edge derivative is
  // dL/d(source activation), not dL/d(weight); both are exposed for inspection.
  function edgeValues(edge,frame){
    const {destination,key}=edge, r=frame.forward.neurons[destination], active=frame.trace;
    const weight=frame.parameters[destination][key];
    const before=active?.before[destination][key];
    const b=frame.phase==='backward'||frame.phase==='update'?active?.backward.neurons[destination]:null;
    return {weight,contribution:key==='weight1'?r.contribution1:r.contribution2,
      traceContribution:active?.forward.neurons[destination][key==='weight1'?'contribution1':'contribution2'],
      propagated:b?b.weightedSumSlope*before:undefined,gradient:b?.gradients[key],
      change:frame.phase==='update'?active?.changes[destination][key]:undefined,before,
      after:frame.phase==='update'?active?.after[destination][key]:undefined};
  }
  function pulseValue(edge,frame){
    const v=edgeValues(edge,frame);
    return frame.phase==='forward'?v.traceContribution:frame.phase==='backward'?v.propagated:undefined;
  }
  function create(canvas,select,detail){
    const ctx=canvas.getContext('2d');
    const camera={yaw:-.23,pitch:.13,zoom:1};
    const motion=typeof matchMedia==='function'?matchMedia('(prefers-reduced-motion: reduce)'):{matches:false};
    let frame=null, layout=null, lastKey=null, start=0, animation=null, progress=1, paused=false, visible=true, hit=[], drag=null;
    const duration=620;
    function stopFrame(){if(animation!==null){cancelAnimationFrame(animation);animation=null;}}
    function animate(now){animation=null;if(!visible||paused||!frame)return;progress=motion.matches?1:clamp((now-start)/duration,0,1);draw();if(progress<1)animation=requestAnimationFrame(animate);}
    function resize(){const w=Math.max(1,canvas.clientWidth),h=Math.max(1,canvas.clientHeight),dpr=Math.min(2,window.devicePixelRatio||1);const pw=Math.round(w*dpr),ph=Math.round(h*dpr);if(canvas.width!==pw||canvas.height!==ph){canvas.width=pw;canvas.height=ph;}ctx.setTransform(dpr,0,0,dpr,0,0);return {w,h};}
    function line(a,b,color,width){ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.strokeStyle=color;ctx.lineWidth=width;ctx.stroke();}
    function label(text,x,y,color='#d9e9f8',size=12){ctx.font=`600 ${size}px system-ui`;ctx.textAlign='center';ctx.textBaseline='middle';ctx.lineWidth=4;ctx.strokeStyle='#07121f';ctx.strokeText(text,x,y);ctx.fillStyle=color;ctx.fillText(text,x,y);}
    function draw(){
      if(!frame||!visible)return;
      const {w,h}=resize();if(w<5||h<5)return;
      ctx.clearRect(0,0,w,h);ctx.lineCap='round';
      const bg=ctx.createRadialGradient(w*.5,h*.42,0,w*.5,h*.5,w*.65);bg.addColorStop(0,'#142a43');bg.addColorStop(.7,'#081625');bg.addColorStop(1,'#050c16');ctx.fillStyle=bg;ctx.fillRect(0,0,w,h);
      const P=p=>project(p,camera,w,h), pos=Object.fromEntries(Object.entries(layout.nodes).map(([id,p])=>[id,P(p)]));
      // A faint spatial reference grid, not a loss surface or data.
      for(let i=-3;i<=3;i++){line(P([i,1.65,-1.6]),P([i,1.65,1.6]),'#25405b66',1);line(P([-3,1.65,i*.5]),P([3,1.65,i*.5]),'#25405b66',1);}
      const phase=frame.phase, chosen=select.value, scale=Math.min(w/640,h/360), compact=w<460;
      const edges=layout.edges.map(e=>({e,a:pos[e.source],b:pos[e.destination]})).sort((u,v)=>(u.a.depth+u.b.depth)-(v.a.depth+v.b.depth));
      hit=[];
      for(const {e,a,b} of edges){
        const v=edgeValues(e,frame), color=v.weight<0?AMBER:v.weight>0?BLUE:'#a4b4c5';
        // Only line width is interpolated during an update. Numeric labels and
        // inspector always show the true committed weight, never a fake value.
        const weight=phase==='update'&&v.before!==undefined?mix(v.before,v.weight,smooth(progress)):v.weight;
        const thickness=(1.5+Math.min(8,Math.abs(weight))*.8)*Math.max(.65,scale);
        ctx.shadowColor=color;ctx.shadowBlur=chosen===e.id?16:7;line(a,b,color+'55',thickness+5);ctx.shadowBlur=0;line(a,b,color,thickness);
        if(chosen===e.id){ctx.setLineDash([3,5]);line(a,b,'#ffffff',1);ctx.setLineDash([]);}
        if(phase==='forward'||phase==='backward'){
          const value=pulseValue(e,frame), hidden=frame.mode==='hidden-xor';
          const layer=phase==='forward'?e.layer:1-e.layer;
          const t=hidden?progress*2-layer:progress;
          if(value!==undefined&&value!==0&&t>=0&&t<=1){
            const q=phase==='forward'?t:1-t,x=mix(a.x,b.x,q),y=mix(a.y,b.y,q),c=value<0?AMBER:phase==='backward'?VIOLET:BLUE;
            const r=3+Math.min(8,Math.sqrt(Math.abs(value))*5);
            ctx.shadowColor=c;ctx.shadowBlur=20;ctx.fillStyle=c;ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.fill();ctx.shadowBlur=0;
          }
        }
        const t=(e.source==='input1'||e.source==='hidden1') ? .28 : .72;
        const lx=mix(a.x,b.x,t),ly=mix(a.y,b.y,t)-12;
        if(!compact||chosen===e.id)label(fmt(v.weight),lx,ly,color,compact?10:12);
        if(phase==='update'&&v.change!==undefined&&v.change!==0&&progress<1){
          ctx.globalAlpha=1-progress;line(a,b,GREEN,thickness+3);ctx.globalAlpha=1;
        }
        hit.push({id:e.id,a,b});
      }
      for(const [id,p] of Object.entries(pos).sort((a,b)=>a[1].depth-b[1].depth)){
        const input=id.startsWith('input'), value=input?frame.example[id]:frame.forward.neurons[id].prediction;
        const r=clamp(p.scale*.36,15,42), selected=chosen===id;
        const halo=ctx.createRadialGradient(p.x,p.y,r*.4,p.x,p.y,r*1.9);halo.addColorStop(0,`rgba(78,192,255,${.10+.36*value})`);halo.addColorStop(1,'rgba(78,192,255,0)');ctx.fillStyle=halo;ctx.beginPath();ctx.arc(p.x,p.y,r*1.9,0,Math.PI*2);ctx.fill();
        const sphere=ctx.createRadialGradient(p.x-r*.28,p.y-r*.3,r*.04,p.x,p.y,r);sphere.addColorStop(0,`rgba(187,232,255,${.25+.75*value})`);sphere.addColorStop(.45,`rgb(${Math.round(18+24*value)},${Math.round(49+95*value)},${Math.round(78+125*value)})`);sphere.addColorStop(1,'#081726');ctx.fillStyle=sphere;ctx.beginPath();ctx.arc(p.x,p.y,r,0,Math.PI*2);ctx.fill();ctx.strokeStyle=selected?'#ffffff':BLUE;ctx.lineWidth=selected?2.4:1.2;ctx.stroke();
        label(fmt(value),p.x,p.y,'#ffffff',compact?11:15);label(names[id],p.x,p.y+r+13,'#d9e9f8',compact?10:12);
        if(!input){label('b '+fmt(frame.parameters[id].bias),p.x,p.y+r+28,'#a9bfd5',compact?9:11);if(phase==='update'&&frame.trace?.changes[id].bias!==0&&progress<1){ctx.globalAlpha=1-progress;ctx.strokeStyle=GREEN;ctx.lineWidth=2;ctx.beginPath();ctx.arc(p.x,p.y,r+5+progress*8,0,Math.PI*2);ctx.stroke();ctx.globalAlpha=1;}}
        hit.push({id,p,r});
      }
      ctx.fillStyle='#a5bad0';ctx.font='11px system-ui';ctx.textAlign='left';ctx.textBaseline='top';ctx.fillText('LIVE NETWORK / '+(frame.mode==='hidden-xor'?'2–2–1':'2–1'),12,12);
      ctx.textAlign='right';ctx.fillStyle=phase==='backward'?VIOLET:phase==='update'?GREEN:BLUE;ctx.fillText(({inspect:'INSPECT',forward:'FORWARD PASS',backward:'BACKPROPAGATION',update:'GRADIENT DESCENT'})[phase],w-12,12);
      ctx.textAlign='left';ctx.fillStyle='#a5bad0';ctx.fillText('Loss: '+fmt(frame.forward.loss),12,h-20);
    }
    function describe(){
      if(!frame)return;const id=select.value,e=layout.edges.find(x=>x.id===id), p=frame.parameters[id], a=frame.trace, phase=frame.phase;
      let title,items;
      if(e){const v=edgeValues(e,frame);title=names[e.source]+' → '+names[e.destination];items=[['Current weight',v.weight],['Current weighted contribution',v.contribution],['Pre-update weight',phase==='update'?v.before:undefined],['Forward trace contribution',v.traceContribution],['Backward derivative along edge',v.propagated],['Weight gradient dL/dw',v.gradient],['Actual weight change',v.change]];}
      else if(p){const r=frame.forward.neurons[id],b=phase==='backward'||phase==='update'?a?.backward.neurons[id]:null;title=names[id];items=[['Current activation',r.prediction],['Current weighted sum',r.weightedSum],['Current bias',p.bias],['Pre-update activation',phase==='update'?a?.forward.neurons[id].prediction:undefined],['Loss derivative dL/dz',b?.weightedSumSlope],['Bias gradient',b?.gradients.bias],['Actual bias change',phase==='update'?a?.changes[id].bias:undefined]];if(id==='output')items.push(['Current target',frame.example.target],['Current squared error',frame.forward.loss]);}
      else {title=names[id]||'Select a component';items=[['Input value',frame.example[id]]];}
      detail.replaceChildren();const heading=document.createElement('strong');heading.textContent=title;detail.append(heading);const dl=document.createElement('dl');for(const [key,val] of items){const dt=document.createElement('dt'),dd=document.createElement('dd');dt.textContent=key;dd.textContent=detailFmt(val);dl.append(dt,dd);}detail.append(dl);
    }
    function setFrame(next){
      if(!frame||next.mode!==frame.mode){layout=geometry(next.mode);select.replaceChildren(...Object.keys(layout.nodes).map(id=>new Option(names[id],id)),...layout.edges.map(e=>new Option(names[e.source]+' → '+names[e.destination],e.id)));select.value='output';}
      frame=next;const key=next.trace===lastKey?.trace&&next.phase===lastKey?.phase&&next.mode===lastKey?.mode;
      if(!key){lastKey={trace:next.trace,phase:next.phase,mode:next.mode};stopFrame();progress=next.phase==='inspect'||motion.matches||!next.animate?1:0;start=performance.now();}
      describe();draw();if(progress<1&&!paused&&visible&&animation===null)animation=requestAnimationFrame(animate);
    }
    function setPaused(value){paused=value;stopFrame();if(!value&&progress<1&&visible){start=performance.now()-progress*duration;animation=requestAnimationFrame(animate);}}
    function setVisible(value){visible=value;stopFrame();if(value){draw();if(progress<1&&!paused){start=performance.now()-progress*duration;animation=requestAnimationFrame(animate);}}}
    function rotate(yaw,pitch){camera.yaw=clamp(camera.yaw+yaw,-1.15,1.15);camera.pitch=clamp(camera.pitch+pitch,-.7,.7);draw();}
    function zoom(factor){camera.zoom=clamp(camera.zoom*factor,.65,1.55);draw();}
    function reset(){Object.assign(camera,{yaw:-.23,pitch:.13,zoom:1});draw();}
    function choose(x,y){let best=null,dist=Infinity;for(const h of hit.filter(h=>h.p)){const d=Math.hypot(x-h.p.x,y-h.p.y);if(d<h.r+6&&d<dist){dist=d;best=h.id;}}if(!best)for(const h of hit.filter(h=>h.a)){const dx=h.b.x-h.a.x,dy=h.b.y-h.a.y,t=clamp(((x-h.a.x)*dx+(y-h.a.y)*dy)/(dx*dx+dy*dy||1),0,1),d=Math.hypot(x-h.a.x-t*dx,y-h.a.y-t*dy);if(d<12&&d<dist){dist=d;best=h.id;}}if(best){select.value=best;describe();draw();}}
    canvas.addEventListener('pointerdown',e=>{if(e.button!==0)return;drag={x:e.clientX,y:e.clientY,travel:0};canvas.setPointerCapture(e.pointerId);});
    canvas.addEventListener('pointermove',e=>{if(!drag)return;const dx=e.clientX-drag.x,dy=e.clientY-drag.y;drag.travel+=Math.hypot(dx,dy);drag.x=e.clientX;drag.y=e.clientY;rotate(dx*.008,dy*.008);});
    canvas.addEventListener('pointerup',e=>{if(drag&&drag.travel<5){const r=canvas.getBoundingClientRect();choose(e.clientX-r.left,e.clientY-r.top);}drag=null;});canvas.addEventListener('pointercancel',()=>{drag=null;});
    select.addEventListener('change',()=>{describe();draw();});
    new ResizeObserver(draw).observe(canvas);
    return {setFrame,setPaused,setVisible,rotate,zoom,reset};
  }
  const api=Object.freeze({geometry,project,edgeValues,pulseValue,create});
  if(typeof module==='object'&&module.exports)module.exports=api;else root.Network3D=api;
})(globalThis);
