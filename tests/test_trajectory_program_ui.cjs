"use strict"
const test = require("node:test")
const assert = require("node:assert/strict")
const fs = require("node:fs")
const path = require("node:path")
const api = require("../ui/plugins/ui/trajectory-program.plugin.js")
const copy = value => JSON.parse(JSON.stringify(value))
const p = () => ({...copy(api.DEFAULT_PROGRAM),enabled:true})
const request = () => ({prompt:"an iridescent mechanical garden",seed:2,width:512,height:512,num_outputs:1,num_inference_steps:30,sampler_name:"euler",use_stable_diffusion_model:"sd-v1-4",trajectory_program:p()})
const branch = extra => ({after_step:8,...extra})
const flush = () => new Promise(resolve => setImmediate(resolve))

test("neutral default preserves explicit seed, model, dimensions and chosen profile", () => {
  const r=request();r.width=1024;r.height=768;r.vram_usage_level="low";r.auto_vram_safety=false
  const out=api.validateRequest(r)
  for(const key of ["seed","width","height","use_stable_diffusion_model","vram_usage_level","auto_vram_safety"])assert.equal(out[key],r[key])
  assert.equal(out.trajectory_program.branch,null)
  assert.equal(out.trajectory_program.churn.points[0].value,0)
  assert.deepEqual(r.trajectory_program,p())
})
test("ordinary Generate strips both experimental payloads without validating retained controls", () => {
  const task={reqBody:{...request(),trajectory_budget:{max_seconds:1}}}
  const result=api.requestForWorkspace(task,{workspace:"vanilla",enabled:true,program:{corrupt:true}})
  assert.equal(result,task);assert.equal(result.reqBody.trajectory_program,undefined);assert.equal(result.reqBody.trajectory_budget,undefined)
  assert.equal(result.reqBody.seed,2);assert.equal(result.reqBody.width,512)
})
test("unknown workspace and unchecked program fail closed", () => {
  for(const options of [{workspace:undefined,enabled:true},{workspace:"sampler",enabled:false}]){
    const result=api.requestForWorkspace({reqBody:request()},options)
    assert.equal(result.reqBody.trajectory_program,undefined)
  }
})
test("active request validates rather than silently changing selected sampler", () => {
  assert.throws(()=>api.requestForWorkspace({reqBody:request()},{workspace:"sampler",enabled:true,backend:"ed_classic",program:{...p(),solver:"heun"}}),/main Sampler/)
})
test("classic plain txt2img compatibility is explicit", () => {
  for(const backend of ["ed_diffusers","sdkit3","forge"])assert.throws(()=>api.validateRequest(request(),backend),/classic/)
  for(const key of ["init_image","init_image_mask","mask","control_image"]){const r=request();r[key]="data:image/png;base64,x";assert.throws(()=>api.validateRequest(r),/txt2img/)}
  const refs=request();refs.ref_images=["x"];assert.throws(()=>api.validateRequest(refs),/txt2img/)
  const mixed=request();mixed.circuit_bend={enabled:true};assert.throws(()=>api.validateRequest(mixed),/Circuit bend/)
})
test("explicit seed and one-image contracts reject random or parallel changes", () => {
  for(const seed of [-1,4294967296,2.2,true,"2",NaN]){const r=request();r.seed=seed;assert.throws(()=>api.validateRequest(r),/seed/i)}
  const r=request();r.used_random_seed=true;assert.throws(()=>api.validateRequest(r),/explicit/)
  r.used_random_seed=false;r.num_outputs=2;assert.throws(()=>api.validateRequest(r),/one image/)
})
test("invalid latent dimensions are rejected rather than rounded", () => {
  for(const dims of [[511,512],[512,513],[32,512],[Infinity,512]]){const r=request();[r.width,r.height]=dims;assert.throws(()=>api.validateRequest(r))}
})
test("curves hold endpoints and distinguish linear, hold and smoothstep", () => {
  const curve={interpolation:"linear",points:[{at:.25,value:0},{at:.75,value:1}]}
  assert.equal(api.curveValue(curve,0),0);assert.equal(api.curveValue(curve,1),1);assert.equal(api.curveValue(curve,.5),.5)
  assert.equal(api.curveValue({...curve,interpolation:"hold"},.5),0)
  assert.equal(api.curveValue({...curve,interpolation:"hold"},.75),1)
  assert.equal(api.curveValue({...curve,interpolation:"smoothstep"},.375),.15625)
})
test("strict curves reject unknown keys, duplicates, descending times and limits", () => {
  for(const points of [[],[{at:0,value:0},{at:0,value:1}],[{at:.9,value:0},{at:.1,value:1}],[{at:0,value:Infinity}],[{at:0,value:101}],Array.from({length:33},(_,i)=>({at:i/32,value:0}))]){
    assert.throws(()=>api.validateCurve({interpolation:"linear",points},0,100,"Churn",0))
  }
  assert.throws(()=>api.validateProgram({...p(),churn:{points:[{at:0,value:0}],sigma:"karras"}},30),/Unknown/)
})
test("timeline handoffs and fork use completed-step boundary, not update index", () => {
  const program=api.validateProgram({...p(),handoffs:[{after_step:8,solver:"heun"}],branch:branch({solver:"euler",handoffs:[{after_step:12,solver:"heun"}]})},30)
  const t=api.timeline(program,30)
  assert.equal(t[7].solver,"euler");assert.equal(t[8].solver,"heun")
  assert.equal(t[7].branch_solver,null);assert.equal(t[8].branch_solver,"euler")
  assert.equal(t[11].branch_solver,"euler");assert.equal(t[12].branch_solver,"heun")
  assert.equal(t[0].progress,0);assert.equal(t[29].progress,1)
})
test("branch from initial latent and single-update neutral program are expressible", () => {
  const program=api.validateProgram({...p(),branch:{after_step:0}},1),t=api.timeline(program,1)
  assert.equal(t[0].completed_before,0);assert.equal(t[0].progress,0);assert.equal(t[0].branch_solver,"heun")
})
test("invalid handoffs, unknown solver/history and fork beyond run refuse", () => {
  for(const program of [
    {...p(),handoffs:[{after_step:30,solver:"heun"}]},
    {...p(),handoffs:[{after_step:9,solver:"heun"},{after_step:8,solver:"euler"}]},
    {...p(),solver:"dpmpp_2m"},
    {...p(),history:"shared"},
    {...p(),branch:{after_step:30}},
    {...p(),branch:{after_step:8,handoffs:[{after_step:8,solver:"heun"}]}}
  ])assert.throws(()=>api.validateProgram(program,30))
})
test("mask endpoints, inversion, band and radial feather have bounded semantics", () => {
  const m=api.validateMask({kind:"linear"})
  assert.equal(api.maskValue(m,0,.5),0);assert.equal(api.maskValue(m,1,.5),1);assert.equal(api.maskValue(m,.5,.5),.5)
  assert.equal(api.maskValue({...m,invert:true},.25,.5),1)
  const radial=api.validateMask({kind:"radial",radius:.2,feather:.1})
  assert.equal(api.maskValue(radial,.5,.5),1);assert.equal(api.maskValue(radial,.9,.5),0)
  const band=api.validateMask({kind:"band",start:.3,end:.7,feather:0})
  assert.equal(api.maskValue(band,.5,.9),1);assert.equal(api.maskValue(band,.1,.9),0)
  assert.throws(()=>api.validateMask({start:.8,end:.2}));assert.throws(()=>api.validateMask({radius:0}));assert.throws(()=>api.validateMask({invert:1}))
})
test("budget bounds refuse changes outside contract without clamping", () => {
  assert.deepEqual(api.validateBudget(),api.DEFAULT_BUDGET)
  for(const budget of [{max_capture_mib:-1},{max_latent_mib:1025},{max_preview_frames:65},{max_preview_frames:2.5},{max_model_evaluations:0},{max_seconds:3601},{max_vram:2}])assert.throws(()=>api.validateBudget(budget))
})
test("portable experiment roundtrip preserves independent curve interpolation and fixed request", () => {
  const r=request();r.trajectory_program={...p(),noise_scale:{interpolation:"hold",points:[{at:0,value:1},{at:.5,value:.7}]},branch:branch({exchange:{interpolation:"smoothstep",points:[{at:0,value:0},{at:1,value:.4}]}})}
  const e=api.experiment(r),restored=api.parseExperiment(JSON.stringify(e))
  assert.deepEqual(restored,e);assert.equal(restored.request.width,512);assert.equal(restored.request.seed,2)
  assert.equal(restored.request.trajectory_program.noise_scale.interpolation,"hold")
  assert.equal(restored.request.trajectory_program.branch.exchange.interpolation,"smoothstep")
  assert.throws(()=>api.parseExperiment(JSON.stringify({...e,schema:"unknown"})),/version/)
  assert.throws(()=>api.parseExperiment(" ".repeat(api.MAX_FILE_BYTES+1)),/1 MiB/)
})
test("recipe persistence is explicitly bounded and replaces names", () => {
  const storage={value:null,getItem(){return this.value},setItem(_,v){this.value=v}}
  for(let i=0;i<16;i++){const r=request();r.trajectory_program.name="Test "+i;api.saveLocal(storage,api.experiment(r))}
  assert.equal(JSON.parse(storage.value).length,12)
  const r=request();r.trajectory_program.name="Test 15";r.seed=5;api.saveLocal(storage,api.experiment(r))
  assert.equal(JSON.parse(storage.value).length,12);assert.equal(JSON.parse(storage.value)[0].request.seed,5)
})
test("bounded inspector retains final return without modifying requested captures", () => {
  const r=request(),outputs=Array.from({length:90},(_,i)=>({data:"data:image/png;base64,AA==",output_step:i+1,is_intermediate:i<89}))
  const out=api.boundedFrames(outputs,r);assert.equal(out.frames.length,64);assert.equal(out.omitted,26)
  assert.equal(out.frames.at(-1).step,90);assert.equal(out.frames.at(-1).representation,"final")
  assert.equal(outputs.length,90);assert.equal(r.num_inference_steps,30)
})
test("preview URL policy blocks remote, SVG and active protocols", () => {
  const origin="http://127.0.0.1:9000/"
  assert.equal(api.safePreviewSource("/image/tmp/a.png",origin),origin+"image/tmp/a.png")
  assert.equal(api.safePreviewSource("data:image/png;base64,AA==",origin),"data:image/png;base64,AA==")
  for(const url of ["https://example.org/a.png","javascript:alert(1)","data:image/svg+xml;base64,AA==","file:///C:/secret.png","//example.org/a.png"])assert.throws(()=>api.safePreviewSource(url,origin))
})
test("asynchronous scrub discards obsolete decode and coalesces pending requests", async () => {
  const pending=[],accepted=[],disposed=[];let concurrent=0,peak=0
  const preview=new api.LatestPreview((frame,signal)=>new Promise(resolve=>{concurrent++;peak=Math.max(peak,concurrent);pending.push({frame,signal,resolve:value=>{concurrent--;resolve(value)}})}),x=>disposed.push(x))
  preview.show("A",x=>accepted.push(x));preview.show("B",x=>accepted.push(x));preview.show("C",x=>accepted.push(x))
  assert.equal(pending.length,1);assert.equal(pending[0].signal.aborted,true)
  pending[0].resolve("decoded A");await flush()
  assert.equal(pending.length,2);assert.equal(pending[1].frame,"C")
  pending[1].resolve("decoded C");await flush()
  assert.deepEqual(accepted,["decoded C"]);assert.deepEqual(disposed,["decoded A"]);assert.equal(peak,1)
  preview.clear();assert.deepEqual(disposed,["decoded A","decoded C"])
})
test("clear invalidates in-flight decode and suppressed failures never replace newer frame", async () => {
  let resolve,reject;const accepted=[],failed=[],disposed=[]
  const preview=new api.LatestPreview(()=>new Promise((a,b)=>{resolve=a;reject=b}),x=>disposed.push(x))
  preview.show("A",x=>accepted.push(x),e=>failed.push(e));preview.clear();resolve("late");await flush()
  assert.deepEqual(accepted,[]);assert.deepEqual(disposed,["late"])
  preview.show("B",x=>accepted.push(x),e=>failed.push(e));preview.clear();reject(Error("old failure"));await flush()
  assert.deepEqual(failed,[])
})
test("preset bank is valid, distinct and explicitly unqualified", () => {
  const bank=JSON.parse(fs.readFileSync(path.join(__dirname,"../ui/media/trajectory-program-presets.json"),"utf8"))
  assert.equal(bank.schema,api.PRESET_SCHEMA);assert.equal(bank.inference_status,"not-run")
  assert(bank.recipes.length>=8);assert.equal(new Set(bank.recipes.map(r=>r.id)).size,bank.recipes.length)
  for(const recipe of bank.recipes){
    api.validateProgram(recipe.program,recipe.evaluation.steps)
    assert.deepEqual(recipe.evaluation.generation_seeds,[2,3,4,5]);assert.equal(recipe.evaluation.width,512);assert.equal(recipe.evaluation.height,512)
  }
})

test("rectangular radial masks use actual latent-cell physical aspect and bounded sampling", () => {
  const m=api.validateMask({kind:"radial",radius:.2,feather:.1})
  assert(Math.abs(api.maskValue(m,.6,.5,128,64)-api.maskValue(m,.5,.7,128,64))<1e-12)
  const image=api.maskPreview(m,64,64)
  assert.equal(image.width,64);assert.equal(image.height,64);assert.equal(image.sampled,false)
  assert.equal(image.values[0],api.maskValue(m,.5/64,.5/64,64,64))
  const large=api.maskPreview(m,2048,1024)
  assert.equal(large.width,128);assert.equal(large.height,64);assert.equal(large.values.length,8192);assert.equal(large.sampled,true)
})
test("observation metadata preserves flattened native sigma and sampler identity", () => {
  const out=api.boundedFrames([{data:"data:image/png;base64,AA==",output_step:5,is_intermediate:true,sigma:.4,active_sampler:"heun",observation_phase:"before_update",metadata:{next_update:6}}],request())
  assert.equal(out.frames[0].metadata.sigma,.4);assert.equal(out.frames[0].metadata.active_sampler,"heun")
  assert.equal(out.frames[0].metadata.next_update,6);assert.equal(out.frames[0].metadata.data,undefined)
})
test("whole request identity rejects wrong prompt model resolution and budget", () => {
  const a=api.validateRequest(request()),b=copy(a)
  b.session_id="another transport";assert.equal(api.requestIdentity(a),api.requestIdentity(b))
  for(const [key,value]of [["prompt","another scene"],["use_stable_diffusion_model","another model"],["width",1024],["vram_usage_level","high"]]){
    const c={...a,[key]:value};assert.notEqual(api.requestIdentity(a),api.requestIdentity(c))
  }
  const c=copy(a);c.trajectory_budget.max_seconds=42;assert.notEqual(api.requestIdentity(a),api.requestIdentity(c))
})
test("sampling provenance and numerical progress survive portable export", () => {
  const e=api.experiment(request());e.sampling_metadata={source_sha256:{"trajectory_engine.py":"abc"},trace:[{completed_steps:1,sigma:.5}],program_sha256:"def"}
  e.trajectory_progress={completed_steps:3,next_update:4}
  assert.deepEqual(api.parseExperiment(JSON.stringify(e)).sampling_metadata,e.sampling_metadata)
  assert.deepEqual(api.parseExperiment(JSON.stringify(e)).trajectory_progress,e.trajectory_progress)
})
test("older recorder and unsupported model modifiers cannot silently combine", () => {
  const r=request();r.trajectory={enabled:true};assert.throws(()=>api.validateRequest(r),/older trajectory/)
  delete r.trajectory
  for(const key of ["use_lora_model","use_hypernetwork_model","use_controlnet_model","use_embeddings_model","use_text_encoder_model"]){
    const modified={...r,[key]:"unqualified"};assert.throws(()=>api.validateRequest(modified),/unmodified/)
  }
})
test("unicode trajectory names obey the same codepoint limit as Python", () => {
  assert.equal(api.validateProgram({...p(),name:"🌱".repeat(80)},30).name.length,160)
  assert.throws(()=>api.validateProgram({...p(),name:"🌱".repeat(81)},30))
})

test("schema default is disabled while explicit authored requests opt in", () => {
  assert.equal(api.validateProgram({},30).enabled,false)
  const r=request();r.trajectory_program={};assert.throws(()=>api.validateRequest(r),/Enable/)
  r.trajectory_program=p();r.tiling="none";assert.equal(api.validateRequest(r).tiling,"none")
  for(const key of ["use_face_correction","use_upscale"]){const modified={...r,[key]:"enabled"};assert.throws(()=>api.validateRequest(modified),/postprocessing/)}
  assert.throws(()=>api.validateRequest({...r,scheduler_name:"karras"}),/native sigma/)
})
