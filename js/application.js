/* Application controller. No training mathematics is reimplemented here. */
(function () {
  'use strict';
  const nn=NeuralNetwork, renderer=NetworkRenderer;
  const $=id=>document.getElementById(id);
  const scene=Network3D.create($('network-canvas'),$('component-select'),$('component-detail'));
  const surface=LearningSurface.create($('surface-canvas'));
  const names={hidden1:'Hidden 1',hidden2:'Hidden 2',output:'Output'};
  const descriptions={neuron:'Experiment with one example, then watch a single sigmoid neuron adjust its parameters.',or:'A single sigmoid neuron can separate the OR examples with one straight decision boundary.',xor:'A single sigmoid neuron cannot correctly classify all four XOR examples; training cannot change its architecture.', 'hidden-xor':'Two hidden neurons and one output neuron can learn XOR. Different initial parameters may prevent successful convergence.'};
  let mode, session, examples, initialExample, pending=null, trace=null, phase='inspect', timer=null, dirty=false;
  const fmt=v=>v===null||v===undefined?'—':Math.abs(v)>=1e6||(v!==0&&Math.abs(v)<.000001)?v.toExponential(5):v.toFixed(6);
  const value=id=>{const el=$(id); if(el.value.trim()===''||!el.checkValidity()||!Number.isFinite(el.valueAsNumber))throw new Error(`Invalid value: ${el.labels?.[0]?.textContent.trim()||id}`);return el.valueAsNumber;};
  function status(message){$('status').textContent=message;}
  function animatedView(){return $('network-view').value==='3d'?scene:$('network-view').value==='surface'?surface:null;}
  function clearError(){$('error').hidden=true;$('error').textContent='';}
  function report(error){stop();$('error').textContent=error.message;$('error').hidden=false;controls();}
  function safe(fn){return (...args)=>{clearError();try{fn(...args);}catch(e){report(e);}};}
  function stop(){if(timer!==null){clearTimeout(timer);timer=null;}}
  function fields(parameters){
    $('parameter-fields').replaceChildren();
    for(const [name,p] of Object.entries(parameters)){
      const group=document.createElement('div');group.className='parameter-group';
      const h=document.createElement('h3');h.textContent=names[name];group.append(h);
      const grid=document.createElement('div');grid.className='parameter-grid';
      for(const [key,v] of Object.entries(p)){
        const l=document.createElement('label');l.textContent=key==='weight1'?'Weight 1':key==='weight2'?'Weight 2':'Bias';
        const input=document.createElement('input');input.type='number';input.step='any';input.id=`${name}-${key}`;input.value=v;input.addEventListener('input',markDirty);l.append(input);grid.append(l);
      }group.append(grid);$('parameter-fields').append(group);
    }
  }
  function syncFields(){const s=session.state();for(const [name,p] of Object.entries(s.parameters))for(const [key,v] of Object.entries(p))$(`${name}-${key}`).value=String(v);$('rate').value=s.learningRate;if(mode==='neuron')for(const key of ['input1','input2','target'])$(key).value=initialExample[key];}
  function makeSession(parameters,learningRate,example){
    // Construct and validate before replacing the current experiment.
    const next=new nn.TrainingSession(mode,{parameters,learningRate,...(mode==='neuron'?{examples:[example]}:{})});
    next.evaluate();stop();session=next;initialExample=example;examples=mode==='neuron'?[example]:nn.dataset(mode);pending=null;trace=null;phase='inspect';dirty=false;scene.setPaused(false);surface.setPaused(false);
    fields(session.state().parameters);syncFields();
    $('inspect').replaceChildren(...examples.map((e,i)=>new Option(`${e.input1}, ${e.input2} → ${e.target}`,String(i))));
    $('sigmoid-neuron').replaceChildren(...Object.keys(parameters).map(n=>new Option(names[n],n)));$('sigmoid-neuron').value='output';
    render();
  }
  function defaults(){mode=$('mode').value;$('custom-example').hidden=mode!=='neuron';$('mode-description').textContent=descriptions[mode];$('epoch-limit').value=mode==='hidden-xor'||mode==='xor'?5000:1000;makeSession(nn.defaultParameters(mode),.1,nn.dataset('neuron')[0]);status('Reference parameters restored. Ready to train.');}
  function markDirty(){dirty=true;status('Unapplied edits. Apply or discard them before training.');controls();}
  function apply(){const p=session.state().parameters;for(const [name,params] of Object.entries(p))for(const key of Object.keys(params))params[key]=value(`${name}-${key}`);const e=mode==='neuron'?{input1:value('input1'),input2:value('input2'),target:value('target')}:initialExample;makeSession(p,value('rate'),e);status('Manual parameters applied. A new training history has started.');}
  function inspect(){if(pending)throw new Error('Finish the pending calculation before inspecting another example.');trace=null;phase='inspect';render();status('Inspecting the selected example without training.');}
  function completeExample(){trace=session.stepExample();pending=null;phase='update';$('inspect').value=String(trace.exampleIndex);}
  function stepPhase(){
    const view=animatedView(); if(view)view.setPaused(false);
    if(!pending){const s=session.state();pending=nn.trainExample(mode,s.parameters,examples[s.nextExample],s.learningRate);phase='forward';$('inspect').value=String(s.nextExample);status('Forward pass: prediction and loss calculated. Weights unchanged.');}
    else if(phase==='forward'){phase='backward';status('Backpropagation: gradients calculated. Weights unchanged.');}
    else{completeExample();status('Gradient descent: parameters updated and example recorded.');}
    render();
  }
  function stepExample(){scene.setPaused(false);surface.setPaused(false);completeExample();render();status('One training example completed.');}
  function stepEpoch(){scene.setPaused(false);surface.setPaused(false);trace=session.stepEpoch();pending=null;phase='update';$('inspect').value=String(trace.exampleIndex);render();status('Epoch completed.');}
  function limit(){const n=value('epoch-limit');if(!Number.isSafeInteger(n)||n<1||n>100000)throw new Error('Epoch limit must be an integer from 1 to 100,000.');return n;}
  function run(){const target=limit();if(session.state().completedEpochs>=target){status('Epoch limit reached. Increase the limit or reset the experiment.');return;}
    const view=animatedView(); if(view)view.setPaused(false);
    const tick=safe(()=>{
      const speed=$('speed').value;
      if(speed==='slow'){
        // A pending trace is read-only until the third calculation phase commits it.
        stepPhase();
      }else{
        const batch=speed==='fast'?50:4;
        for(let i=0;i<batch&&session.state().completedEpochs<target;i++)completeExample();
      }
      if(session.state().completedEpochs>=target){stop();render();status(`Training stopped at epoch ${target.toLocaleString()}.`);return;}
      timer=setTimeout(tick,speed==='slow'?760:speed==='normal'?100:16);render();
    });timer=setTimeout(tick,0);controls();status('Training running. Pause to inspect or edit.');}
  function controls(){const running=timer!==null;for(const id of ['play','step-phase','step-example','step-epoch'])$(id).disabled=running||dirty;$('pause').disabled=!running;for(const id of ['mode','epoch-limit','rate','input1','input2','target','apply','discard','defaults','reset'])$(id).disabled=running||((id==='apply'||id==='discard')&&!dirty);$('inspect').disabled=running||!!pending||dirty;for(const el of $('parameter-fields').querySelectorAll('input'))el.disabled=running;}
  function row(parent,values,cls){const tr=document.createElement('tr');for(const [i,v] of values.entries()){const td=document.createElement('td');td.textContent=v;if(cls&&i===values.length-1)td.className=cls;tr.append(td);}parent.append(tr);}
  function render(){
    const s=session.state(),evaluation=session.evaluate(),active=pending||trace,example=active?active.example:examples[Number($('inspect').value)||0];
    // The displayed network uses current committed parameters; the inspector uses the exact pre-update trace.
    const forward=session.inspect(example), detail=active?active.forward:forward, back=active&&phase!=='forward'?active.backward:null;
    if(!dirty)syncFields();
    $('epochs').textContent=s.completedEpochs.toLocaleString();$('examples').textContent=s.completedExamples.toLocaleString();$('correct').textContent=mode==='neuron'&&![0,1].includes(example.target)?'N/A':`${evaluation.correctCount} / ${evaluation.rows.length}`;$('epoch-loss').textContent=fmt(s.lastEpochLoss);
    for(const el of $('phases').children)el.classList.toggle('active',el.dataset.phase===phase);
    const view=$('network-view').value;
    if(view==='2d')renderer.render($('network'),mode,example,s.parameters,forward);
    const frame={mode,example,examples,parameters:s.parameters,forward,trace:active,phase,animate:timer===null||$('speed').value==='slow'};
    scene.setFrame(frame);
    surface.setFrame(frame);
    $('trace-caption').textContent=phase==='update'?'Network: current weights after update. Inspector: the completed example before and after its update.':pending?'Network: unchanged weights; pending example has not been committed.':'Network: selected example at current weights; no training update.';
    $('prediction').textContent=fmt(forward.prediction);$('actual-target').textContent=fmt(forward.target);$('loss').textContent=fmt(forward.loss);
    $('results').replaceChildren();for(const r of evaluation.rows){const binary=[0,1].includes(r.target);row($('results'),[r.input1,r.input2,r.target,fmt(r.prediction),r.classification,binary?(r.correct?'Yes':'No'):'N/A'],binary?(r.correct?'good':'bad'):null);}$('evaluation-loss').textContent=`Current mean loss: ${fmt(evaluation.averageLoss)}`;
    renderer.lossChart($('loss-chart'),session.history());renderer.decisionChart($('decision'),mode,s.parameters,examples,nn);
    const neuron=forward.neurons[$('sigmoid-neuron').value]||forward.neurons.output;renderer.sigmoidChart($('sigmoid-chart'),neuron,nn);$('sigmoid-caption').textContent=`Current z = ${fmt(neuron.weightedSum)}; activation = ${fmt(neuron.prediction)}; tangent slope = ${fmt(nn.sigmoidDerivative(neuron.prediction))}.`;
    $('calculation-caption').textContent=active?`Example (${example.input1}, ${example.input2}), target ${example.target}. ${phase==='update'?'Completed update: values in the first table are from the forward pass before the update.':phase==='backward'?'Gradients visible; update pending.':'Forward pass only; gradients not yet displayed.'} Pre-update loss: ${fmt(detail.loss)}.`:'Read-only inspection at current parameters; step through a training calculation to reveal gradients and updates.';
    $('neuron-details').replaceChildren();$('gradient-details').replaceChildren();
    for(const [name,r] of Object.entries(detail.neurons)){const b=back?.neurons[name];row($('neuron-details'),[names[name],fmt(r.weightedSum),fmt(r.prediction),fmt(nn.sigmoidDerivative(r.prediction)),fmt(b?.lossSlope),fmt(b?.weightedSumSlope)]);for(const key of ['weight1','weight2','bias'])row($('gradient-details'),[`${names[name]} / ${key}`,fmt((active?.before||s.parameters)[name][key]),fmt(b?.gradients[key]),fmt(phase==='update'?active.changes[name][key]:null),fmt(phase==='update'?active.after[name][key]:null)]);}
    controls();
  }
  $('mode').addEventListener('change',safe(defaults));$('defaults').addEventListener('click',safe(defaults));$('apply').addEventListener('click',safe(apply));$('discard').addEventListener('click',safe(()=>{dirty=false;syncFields();controls();status('Unapplied edits discarded.');}));
  $('rate').addEventListener('input',markDirty);for(const id of ['input1','input2','target'])$(id).addEventListener('input',markDirty);
  $('reset').addEventListener('click',safe(()=>{stop();scene.setPaused(false);surface.setPaused(false);session.reset();dirty=false;pending=null;trace=null;phase='inspect';$('inspect').value='0';render();status('Experiment reset to its last applied initial values.');}));
  $('inspect').addEventListener('change',safe(inspect));$('sigmoid-neuron').addEventListener('change',safe(render));$('step-phase').addEventListener('click',safe(stepPhase));$('step-example').addEventListener('click',safe(stepExample));$('step-epoch').addEventListener('click',safe(stepEpoch));$('play').addEventListener('click',safe(run));$('pause').addEventListener('click',safe(()=>{stop();scene.setPaused(true);surface.setPaused(true);controls();status(pending?'Paused within a calculation. No parameter update committed yet.':'Paused at a complete example boundary.');}));
  $('network-view').addEventListener('change',safe(()=>{const view=$('network-view').value;const is3d=view==='3d', isSurface=view==='surface';$('scene3d').hidden=!is3d;$('surface3d').hidden=!isSurface;$('network').hidden=view!=='2d';$('camera-controls').hidden=view==='2d';$('camera-help').hidden=view==='2d';$('camera-help').textContent=view==='surface'?'Drag to rotate the learning surface; use the buttons to tilt or zoom. The surface height is the current prediction, while the posts compare predicted and target values for the training examples.':'Drag to rotate; use the buttons to tilt or zoom. Select a neuron or connection to inspect its actual values. In Slow mode, each phase is displayed before the next calculation.';scene.setVisible(is3d);surface.setVisible(isSurface);render();}));
  for(const [id,fn] of Object.entries({'rotate-left':()=>animatedView()?.rotate(-.15,0),'rotate-right':()=>animatedView()?.rotate(.15,0),'tilt-up':()=>animatedView()?.rotate(0,-.12),'tilt-down':()=>animatedView()?.rotate(0,.12),'zoom-in':()=>animatedView()?.zoom(1.12),'zoom-out':()=>animatedView()?.zoom(1/1.12),'camera-reset':()=>animatedView()?.reset()}))$(id).addEventListener('click',fn);
  safe(defaults)();
})();
