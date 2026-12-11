/* Stage 2: presentation only. Receives snapshots and calculation traces. */
(function (root) {
  'use strict';
  const labels = {hidden1:'Hidden 1', hidden2:'Hidden 2', output:'Output'};
  const fmt = n => Number(n).toFixed(3);
  function render(container, mode, example, parameters, forward) {
    const hidden = mode === 'hidden-xor';
    const nodes = { input1:[78,82], input2:[78,230], output:[562,156] };
    if (hidden) Object.assign(nodes,{hidden1:[320,82],hidden2:[320,230]});
    const edges = hidden ? [['input1','hidden1','weight1'],['input2','hidden1','weight2'],['input1','hidden2','weight1'],['input2','hidden2','weight2'],['hidden1','output','weight1'],['hidden2','output','weight2']] : [['input1','output','weight1'],['input2','output','weight2']];
    let svg = '<svg viewBox="0 0 640 310" role="img" aria-label="Network with labelled activation values, weights and biases">';
    svg += '<g fill="#9eb1c8" font-size="12" text-anchor="middle"><text x="78" y="24">INPUTS</text>' + (hidden?'<text x="320" y="24">HIDDEN LAYER</text>':'') + '<text x="562" y="24">OUTPUT</text></g>';
    for(const [src,dst,key] of edges){
      const [x1,y1]=nodes[src], [x2,y2]=nodes[dst], w=parameters[dst][key];
      const color=w>=0?'#58bdf0':'#f1ab67';
      // Place the weight label before or after the crossing, rather than on top of it.
      const t = src==='input1' ? .27 : .72;
      const x=x1+(x2-x1)*t, y=y1+(y2-y1)*t+(y2===y1?-10:0);
      svg += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${color}" stroke-width="${1+Math.min(Math.abs(w),8)*.65}" opacity=".8"/>`;
      svg += `<text x="${x}" y="${y}" text-anchor="middle" fill="${color}" font-size="12" stroke="#0b1423" stroke-width="4" paint-order="stroke">${fmt(w)}</text>`;
    }
    for(const [id,[x,y]] of Object.entries(nodes)){
      const isInput=id.startsWith('input');
      const value=isInput?example[id]:forward.neurons[id].prediction;
      const label=isInput?(id==='input1'?'Input 1':'Input 2'):labels[id];
      svg += `<circle cx="${x}" cy="${y}" r="32" fill="#0c1a2c" stroke="#80c6f0" stroke-width="1.5"/><circle cx="${x}" cy="${y}" r="29" fill="#58bdf0" opacity="${.08+.52*value}"/><text x="${x}" y="${y+5}" text-anchor="middle" fill="#f1f7ff" font-size="15" font-weight="600">${fmt(value)}</text><text x="${x}" y="${y+48}" text-anchor="middle" fill="#d4e4f8" font-size="12">${label}</text>`;
      if(!isInput) svg+=`<text x="${x}" y="${y+63}" text-anchor="middle" fill="#9eb1c8" font-size="11">bias ${fmt(parameters[id].bias)}</text>`;
    }
    container.innerHTML=svg+'</svg>';
  }
  function axes(ctx,x,y,w,h,xt,yt){
    ctx.strokeStyle='#52677e';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x,y+h);ctx.lineTo(x+w,y+h);ctx.stroke();
    ctx.fillStyle='#b6c9dd';ctx.font='12px system-ui';ctx.textAlign='center';ctx.fillText(xt,x+w/2,y+h+33);ctx.save();ctx.translate(13,y+h/2);ctx.rotate(-Math.PI/2);ctx.fillText(yt,0,0);ctx.restore();
  }
  function lossChart(canvas,history){
    const ctx=canvas.getContext('2d'), x=52,y=20,w=canvas.width-74,h=canvas.height-66;
    ctx.clearRect(0,0,canvas.width,canvas.height);axes(ctx,x,y,w,h,'Epoch','Mean loss');
    // Use a fixed scale of 0 to 1, the full range of squared error for [0,1].
    ctx.font='11px system-ui';ctx.fillStyle='#a5b9cf';ctx.textAlign='right';
    for(let i=0;i<=4;i++){const v=i/4, py=y+h*(1-v);ctx.fillText(v.toFixed(2),x-7,py+4);ctx.strokeStyle='#23374c';ctx.beginPath();ctx.moveTo(x,py);ctx.lineTo(x+w,py);ctx.stroke();}
    if(!history.length){ctx.textAlign='center';ctx.fillText('Run or step through an epoch to begin.',x+w/2,y+h/2);return;}
    ctx.textAlign='center';ctx.fillText('1',x,y+h+16);if(history.length>1)ctx.fillText(String(history.length),x+w,y+h+16);
    ctx.strokeStyle='#58bdf0';ctx.lineWidth=2;ctx.beginPath();
    // Draw min/max envelope per horizontal pixel, retaining narrow spikes.
    const bins=Math.min(history.length,Math.floor(w));
    for(let i=0;i<bins;i++){
      const start=Math.floor(i*history.length/bins),end=Math.floor((i+1)*history.length/bins);
      let lo=1,hi=0;for(let j=start;j<end;j++){lo=Math.min(lo,history[j]);hi=Math.max(hi,history[j]);}
      const px=x+w*start/Math.max(1,history.length-1);const py=y+h*(1-history[start]);
      if(i===0)ctx.moveTo(px,py);else ctx.lineTo(px,py);
      ctx.lineTo(px,y+h*(1-lo));ctx.lineTo(px,y+h*(1-hi));ctx.lineTo(px,py);
    }ctx.stroke();
    if(history.length===1){ctx.fillStyle='#58bdf0';ctx.beginPath();ctx.arc(x,y+h*(1-history[0]),3,0,Math.PI*2);ctx.fill();}
  }
  function decisionChart(canvas,mode,parameters,examples,engine){
    const ctx=canvas.getContext('2d'),x=52,y=19,w=canvas.width-76,h=canvas.height-65,n=32;
    ctx.clearRect(0,0,canvas.width,canvas.height);
    for(let i=0;i<n;i++)for(let j=0;j<n;j++){
      const p=engine.forwardPass(mode,parameters,{input1:(i+.5)/n,input2:(j+.5)/n,target:0}).prediction;
      ctx.fillStyle=p>=.5?'#20567a':'#735036';ctx.fillRect(x+i*w/n,y+h-(j+1)*h/n,w/n+.5,h/n+.5);
    }
    axes(ctx,x,y,w,h,'Input 1','Input 2');ctx.font='11px system-ui';ctx.fillStyle='#c4d4e5';ctx.textAlign='center';ctx.fillText('0',x,y+h+15);ctx.fillText('1',x+w,y+h+15);ctx.fillText('1',x-14,y+4);ctx.fillText('0',x-14,y+h+4);
    for(const e of examples){const px=x+e.input1*w,py=y+h-e.input2*h;ctx.beginPath();ctx.arc(px,py,10,0,Math.PI*2);ctx.fillStyle=e.target>=.5?'#58bdf0':'#f1ab67';ctx.fill();ctx.strokeStyle='#e7eef8';ctx.stroke();ctx.fillStyle='#08121f';ctx.font='bold 11px system-ui';ctx.fillText(String(e.target),px,py+4);}
  }
  function sigmoidChart(canvas,neuron,engine){
    const ctx=canvas.getContext('2d'),x=52,y=18,w=canvas.width-74,h=canvas.height-63,z=neuron.weightedSum, p=neuron.prediction, slope=engine.sigmoidDerivative(p);
    // Keep the current weighted sum visible even after weights have grown.
    const span=Math.max(6,Math.min(1e6,Math.abs(z)+1));
    const mapX=v=>x+w*(v/span+1)/2,mapY=v=>y+h*(1-v);
    ctx.clearRect(0,0,canvas.width,canvas.height);axes(ctx,x,y,w,h,'Weighted sum z','Activation p');ctx.font='11px system-ui';ctx.fillStyle='#b6c9dd';ctx.textAlign='center';ctx.fillText(String(-span.toFixed(1)),x,y+h+16);ctx.fillText('0',x+w/2,y+h+16);ctx.fillText(String(+span.toFixed(1)),x+w,y+h+16);ctx.fillText('1',x-14,y+4);ctx.fillText('0',x-14,y+h+4);
    ctx.save();ctx.beginPath();ctx.rect(x,y,w,h);ctx.clip();ctx.strokeStyle='#58bdf0';ctx.lineWidth=2;ctx.beginPath();for(let i=0;i<=200;i++){const v=span*(2*i/200-1);if(i===0)ctx.moveTo(mapX(v),mapY(engine.sigmoid(v)));else ctx.lineTo(mapX(v),mapY(engine.sigmoid(v)));}ctx.stroke();
    if(Math.abs(z)<=span){ctx.strokeStyle='#f1ab67';ctx.beginPath();ctx.moveTo(mapX(z-span*.15),mapY(p-slope*span*.15));ctx.lineTo(mapX(z+span*.15),mapY(p+slope*span*.15));ctx.stroke();ctx.fillStyle='#f1ab67';ctx.beginPath();ctx.arc(mapX(z),mapY(p),4,0,Math.PI*2);ctx.fill();}ctx.restore();
  }
  root.NetworkRenderer=Object.freeze({render,lossChart,decisionChart,sigmoidChart});
})(globalThis);
