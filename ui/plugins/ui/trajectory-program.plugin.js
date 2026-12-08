/* FlexDiffusion trajectory authoring: explicit opt-in, exact recipes and bounded inspection. */
;(function (root) {
  "use strict"
  const SCHEMA = "flexdiffusion-trajectory-experiment/v1", PRESET_SCHEMA = "flexdiffusion-trajectory-presets/v1"
  const STORAGE_KEY = "flexdiffusion.trajectory-experiments.v1", MAX_FILE_BYTES = 1048576
  const MAX_FRAMES = 64, MAX_RUNS = 6, MAX_SAVED = 12
  const clone = v => JSON.parse(JSON.stringify(v))
  const constant = v => ({ interpolation: "linear", points: [{ at: 0, value: v }] })
  const DEFAULT_MASK = { kind: "uniform", axis: "x", start: .25, end: .75, center_x: .5, center_y: .5, radius: .35, feather: .15, invert: false }
  const DEFAULT_PROGRAM = { version: 1, enabled: false, name: "Untitled trajectory", solver: "euler", handoffs: [], churn: constant(0), noise_scale: constant(1), noise_seed: 0, noise_memory: 0, branch: null }
  const DEFAULT_BUDGET = { max_latent_mib: 128, max_capture_mib: 32, max_preview_frames: 12, max_model_evaluations: 256, max_seconds: 300 }
  function object(v, label) { if (!v || typeof v !== "object" || Array.isArray(v)) throw Error(label + " must be an object"); return v }
  function keys(v, allowed, label) { object(v, label); for (const key of Object.keys(v)) if (!allowed.includes(key)) throw Error("Unknown " + label + " field: " + key) }
  function number(v, low, high, label, integer = false) {
    if (typeof v !== "number" || !Number.isFinite(v) || v < low || v > high || (integer && !Number.isInteger(v))) throw Error(label + " must be " + (integer ? "an integer " : "") + "between " + low + " and " + high)
    return v
  }
  function choice(v, values, label) { if (!values.includes(v)) throw Error("Unsupported " + label + ": " + v); return v }
  function boolean(v, label) { if (typeof v !== "boolean") throw Error(label + " must be true or false"); return v }
  function validateCurve(input, low, high, label, fallback) {
    const v = input === undefined ? constant(fallback) : clone(object(input, label))
    keys(v, ["interpolation", "points"], label); v.interpolation ??= "linear"
    choice(v.interpolation, ["linear", "hold", "smoothstep"], label + " interpolation")
    if (!Array.isArray(v.points) || !v.points.length || v.points.length > 32) throw Error(label + " needs 1–32 points")
    let last = -1
    for (const p of v.points) {
      keys(p, ["at", "value"], label + " point"); number(p.at, 0, 1, label + " position"); number(p.value, low, high, label + " value")
      if (p.at <= last) throw Error(label + " positions must strictly increase"); last = p.at
    }
    return v
  }
  function curveValue(curve, p) {
    const points = curve.points
    if (p <= points[0].at) return points[0].value
    for (let i = 1; i < points.length; i++) if (p < points[i].at) {
      if (curve.interpolation === "hold") return points[i - 1].value
      let t = (p - points[i - 1].at) / (points[i].at - points[i - 1].at)
      if (curve.interpolation === "smoothstep") t = t * t * (3 - 2 * t)
      return points[i - 1].value + (points[i].value - points[i - 1].value) * t
    }
    return points[points.length - 1].value
  }
  function validateMask(input) {
    const v = { ...DEFAULT_MASK, ...(input === undefined ? {} : object(input, "Mask")) }
    keys(v, Object.keys(DEFAULT_MASK), "mask"); choice(v.kind, ["uniform", "linear", "radial", "band"], "mask kind"); choice(v.axis, ["x", "y"], "mask axis")
    for (const k of ["start", "end", "center_x", "center_y", "radius", "feather"]) number(v[k], 0, 1, "Mask " + k)
    if (v.start >= v.end) throw Error("Mask start must be less than end")
    if (!v.radius) throw Error("Mask radius must be positive")
    boolean(v.invert, "Mask inversion"); return v
  }
  const smooth = x => { const t = Math.min(1, Math.max(0, x)); return t * t * (3 - 2 * t) }
  function maskValue(mask, x, y, latentWidth = 1, latentHeight = 1) {
    const c = mask.axis === "x" ? x : y
    let v = 1
    if (mask.kind === "linear") v = smooth((c - mask.start) / (mask.end - mask.start))
    if (mask.kind === "radial") { const shortest = Math.min(latentWidth, latentHeight); const d = Math.hypot((x - mask.center_x) * latentWidth / shortest, (y - mask.center_y) * latentHeight / shortest) - mask.radius; v = d <= 0 ? 1 : mask.feather ? 1 - smooth(d / mask.feather) : 0 }
    if (mask.kind === "band") { const d = Math.max(mask.start - c, c - mask.end, 0); v = d === 0 ? 1 : mask.feather ? 1 - smooth(d / mask.feather) : 0 }
    return mask.invert ? 1 - v : v
  }
  function maskPreview(mask, latentWidth, latentHeight, maximumSide = 128) {
    number(latentWidth,1,2048,"Latent width",true);number(latentHeight,1,2048,"Latent height",true)
    const scale=Math.min(1,maximumSide/Math.max(latentWidth,latentHeight)),width=Math.max(1,Math.round(latentWidth*scale)),height=Math.max(1,Math.round(latentHeight*scale))
    const values=[]
    for(let y=0;y<height;y++)for(let x=0;x<width;x++){
      const ix=Math.min(latentWidth-1,Math.floor((x+.5)*latentWidth/width)),iy=Math.min(latentHeight-1,Math.floor((y+.5)*latentHeight/height))
      values.push(maskValue(mask,(ix+.5)/latentWidth,(iy+.5)/latentHeight,latentWidth,latentHeight))
    }
    return {width,height,values,latent_width:latentWidth,latent_height:latentHeight,sampled:width!==latentWidth||height!==latentHeight}
  }
  function validateHandoffs(input, steps, after = 0) {
    const v = input === undefined ? [] : clone(input)
    if (!Array.isArray(v) || v.length > 32) throw Error("Use at most 32 handoffs")
    let last = after
    for (const h of v) {
      keys(h, ["after_step", "solver"], "handoff"); number(h.after_step, 1, steps - 1, "Handoff completed step", true)
      if (h.after_step <= last) throw Error("Handoffs must strictly increase and follow the branch fork")
      choice(h.solver, ["euler", "heun"], "handoff solver"); last = h.after_step
    }
    return v
  }
  function validateProgram(input, steps) {
    number(steps, 1, 1000, "Inference Steps", true)
    const p = { ...clone(DEFAULT_PROGRAM), ...clone(object(input, "Trajectory program")) }
    keys(p, Object.keys(DEFAULT_PROGRAM), "trajectory program")
    if (p.version !== 1) throw Error("Unsupported trajectory program version")
    boolean(p.enabled, "Program enabled")
    if (typeof p.name !== "string" || !p.name.trim() || Array.from(p.name).length > 80) throw Error("Trajectory name needs 1–80 characters")
    choice(p.solver, ["euler", "heun"], "primary solver")
    p.handoffs = validateHandoffs(p.handoffs, steps)
    p.churn = validateCurve(p.churn, 0, 100, "Churn", 0); p.noise_scale = validateCurve(p.noise_scale, 0, 4, "Noise scale", 1)
    number(p.noise_seed, 0, 4294967295, "Noise seed", true); number(p.noise_memory, 0, 1, "Noise memory")
    if (p.branch !== null) {
      keys(p.branch, ["after_step", "solver", "handoffs", "churn", "noise_scale", "noise_seed", "noise_memory", "exchange", "mask"], "branch")
      const b = { solver: "heun", handoffs: [], noise_seed: 0, noise_memory: 0, ...p.branch }
      number(b.after_step, 0, steps - 1, "Branch completed step", true); choice(b.solver, ["euler", "heun"], "branch solver")
      b.handoffs = validateHandoffs(b.handoffs, steps, b.after_step)
      b.churn = validateCurve(b.churn, 0, 100, "Branch churn", 0); b.noise_scale = validateCurve(b.noise_scale, 0, 4, "Branch noise scale", 1)
      b.exchange = validateCurve(b.exchange, 0, 1, "Exchange", .25); b.mask = validateMask(b.mask)
      number(b.noise_seed, 0, 4294967295, "Branch noise seed", true); number(b.noise_memory, 0, 1, "Branch noise memory")
      p.branch = b
    }
    return p
  }
  function validateBudget(input) {
    const b = { ...DEFAULT_BUDGET, ...(input === undefined ? {} : object(input, "Budget")) }
    keys(b, Object.keys(DEFAULT_BUDGET), "trajectory budget")
    for (const [k, lo, hi, integer] of [["max_latent_mib",1,1024,false],["max_capture_mib",0,512,false],["max_preview_frames",0,64,true],["max_model_evaluations",1,4096,true],["max_seconds",1,3600,false]]) number(b[k],lo,hi,k,integer)
    return b
  }
  function solverAt(solver, handoffs, update) { for (const h of handoffs) if (update > h.after_step) solver = h.solver; return solver }
  function timeline(program, steps) {
    return Array.from({ length: steps }, (_, i) => {
      const p = steps === 1 ? 0 : i / (steps - 1), b = program.branch && i >= program.branch.after_step ? program.branch : null
      return { update: i + 1, completed_before: i, progress: p, solver: solverAt(program.solver, program.handoffs, i + 1), churn: curveValue(program.churn,p),
        noise_scale: curveValue(program.noise_scale,p), branch_solver: b ? solverAt(b.solver,b.handoffs,i+1) : null, exchange: b ? curveValue(b.exchange,p) : 0 }
    })
  }
  function parsePoints(text, interpolation, low, high, label) {
    const points = String(text).split(",").map(token => {
      if (!/^[+]?\d*\.?\d+(?:e[+-]?\d+)?\s*:\s*[+]?\d*\.?\d+(?:e[+-]?\d+)?$/i.test(token.trim())) throw Error(label + ": use position:value pairs, e.g. 0:0, 0.5:12, 1:0")
      const [at,value] = token.split(":").map(Number); return { at, value }
    })
    return validateCurve({ interpolation, points },low,high,label,0)
  }
  function parseHandoffs(text, steps, after = 0) {
    if (!String(text).trim()) return []
    return validateHandoffs(String(text).split(",").map(token => {
      const m = token.trim().match(/^(\d+)\s*:\s*(euler|heun)$/)
      if (!m) throw Error("Handoffs use completed-step:solver, e.g. 8:heun, 20:euler")
      return { after_step: Number(m[1]), solver: m[2] }
    }),steps,after)
  }
  function validateRequest(request, backend = "ed_classic") {
    const r = clone(object(request,"Experiment request"))
    if (backend !== "ed_classic") throw Error("Trajectory authoring requires the classic SD1.x backend")
    if (["init_image","init_image_mask","mask","control_image"].some(k => !!r[k]) || r.ref_images?.length) throw Error("Trajectory authoring supports plain txt2img only")
    if (r.circuit_bend?.enabled) throw Error("Turn off Circuit bend before enabling a trajectory program")
    if (r.trajectory?.enabled) throw Error("Turn off the older trajectory artifact recorder for an authored trajectory")
    if (["use_lora_model","use_hypernetwork_model","use_controlnet_model","controlnet_filter","use_embeddings_model","use_text_encoder_model"].some(k=>Array.isArray(r[k])?r[k].some(Boolean):!!r[k]) || (r.tiling && r.tiling !== "none")) throw Error("Trajectory authoring currently requires an unmodified classic SD1.x model")
    if(r.scheduler_name && r.scheduler_name!=="simple")throw Error("Trajectory authoring uses the exact native sigma schedule")
    if(["use_face_correction","use_upscale"].some(k=>Array.isArray(r[k])?r[k].some(Boolean):!!r[k]))throw Error("Disable postprocessing for source-exact trajectory evaluation")
    number(r.seed,0,4294967295,"Generation seed",true)
    if (r.used_random_seed) throw Error("Use an explicit generation seed")
    for (const k of ["width","height"]) number(r[k],64,16384,k,true)
    if (r.width % 8 || r.height % 8) throw Error("Latent-grid dimensions must be multiples of eight")
    if (r.num_outputs !== 1) throw Error("Trajectory experiments use one image per task")
    r.trajectory_program = validateProgram(r.trajectory_program,r.num_inference_steps); r.trajectory_budget = validateBudget(r.trajectory_budget)
    if (!r.trajectory_program.enabled) throw Error("Enable the trajectory program first")
    if (r.sampler_name !== r.trajectory_program.solver) throw Error("The main Sampler must match the initial trajectory solver")
    if (typeof r.prompt !== "string") throw Error("An experiment needs one resolved prompt")
    return r
  }
  function experiment(request,backend = "ed_classic") { return { schema: SCHEMA, qualification: "experimental; model imagery requires hardware evaluation", request: validateRequest(request,backend) } }
  function parseExperiment(text,backend = "ed_classic") {
    if (typeof text !== "string" || new TextEncoder().encode(text).byteLength > MAX_FILE_BYTES) throw Error("Experiment JSON exceeds 1 MiB")
    const e = JSON.parse(text); keys(e,["schema","qualification","request","observations","sampling_metadata","trajectory_progress"],"experiment")
    if (e.schema !== SCHEMA) throw Error("Unsupported experiment file version")
    e.request = validateRequest(e.request,backend)
    if (e.observations !== undefined && (!Array.isArray(e.observations) || e.observations.length > MAX_FRAMES)) throw Error("Invalid bounded observations")
    if(e.sampling_metadata!==undefined)object(e.sampling_metadata,"Sampling metadata")
    if(e.trajectory_progress!==undefined)object(e.trajectory_progress,"Trajectory progress")
    return e
  }
  function requestIdentity(request) {
    const sort=value=>{
      if(Array.isArray(value))return value.map(sort)
      if(value&&typeof value==="object")return Object.fromEntries(Object.keys(value).sort().filter(k=>!["session_id","request_id"].includes(k)).map(k=>[k,sort(value[k])]))
      return value
    }
    return JSON.stringify(sort(request))
  }
  function requestForWorkspace(task,options) {
    delete task.reqBody.trajectory_program; delete task.reqBody.trajectory_budget
    if (options.workspace !== "sampler" || !options.enabled) return task
    task.reqBody = validateRequest({ ...task.reqBody, trajectory_program: options.program, trajectory_budget: options.budget || clone(DEFAULT_BUDGET) },options.backend)
    return task
  }
  class LatestPreview {
    constructor(load,dispose = () => {}) { this.load=load;this.dispose=dispose;this.generation=0;this.pending=null;this.current=null;this.running=false;this.controller=null }
    show(frame,accept,fail = () => {}) { this.pending={frame,accept,fail,generation:++this.generation};this.controller?.abort();this.drain() }
    async drain() {
      if (this.running) return; this.running=true
      try {
        while (this.pending) {
          const r=this.pending;this.pending=null;const c=new AbortController();this.controller=c
          try {
            const result=await this.load(r.frame,c.signal)
            if (r.generation !== this.generation || c.signal.aborted) { this.dispose(result);continue }
            if(this.current)this.dispose(this.current);this.current=result;r.accept(result)
          } catch(error) { if(r.generation===this.generation && !c.signal.aborted)r.fail(error) }
        }
      } finally { this.controller=null;this.running=false }
    }
    clear() { ++this.generation;this.pending=null;this.controller?.abort();if(this.current)this.dispose(this.current);this.current=null }
  }
  function boundedFrames(outputs,request,maximum=MAX_FRAMES) {
    if(!Array.isArray(outputs))return {frames:[],omitted:0}
    const valid=outputs.filter(o=>o && typeof(o.data||o.path)==="string")
    const kept=valid.length<=maximum?valid:[...valid.slice(0,maximum-1),valid[valid.length-1]]
    return {frames:kept.map((o,i)=>({src:o.data||o.path,step:Number(o.output_step??o.step??(o.is_intermediate?i+1:request.num_inference_steps)),
      representation:o.intermediate_representation||(o.is_intermediate?"denoised":"final"),metadata:clone({...o.sampling_metadata,...o.metadata,...Object.fromEntries(Object.entries(o).filter(([key])=>!["data","path","path_abs","sampling_metadata","metadata"].includes(key)))}),status:o.sampling_status||"unknown"})),omitted:valid.length-kept.length}
  }
  function safePreviewSource(source,origin) {
    if(typeof source!=="string")throw Error("Missing preview source")
    if(/^data:image\/(png|jpe?g|webp);base64,[A-Za-z0-9+/=\r\n]+$/.test(source))return source
    const url=new URL(source,origin)
    if(url.origin!==new URL(origin).origin || !["http:","https:"].includes(url.protocol))throw Error("Preview sources must belong to this app")
    return url.href
  }
  function saveLocal(storage,value) {
    parseExperiment(JSON.stringify(value));let saved=[]
    try{saved=JSON.parse(storage.getItem(STORAGE_KEY)||"[]")}catch(_){}
    if(!Array.isArray(saved))saved=[]
    saved=[value,...saved.filter(v=>v?.request?.trajectory_program?.name!==value.request.trajectory_program.name)].slice(0,MAX_SAVED)
    const text=JSON.stringify(saved)
    if(new TextEncoder().encode(text).byteLength>2*MAX_FILE_BYTES)throw Error("Local catalogue exceeds 2 MiB")
    storage.setItem(STORAGE_KEY,text);return saved
  }
  const API={SCHEMA,PRESET_SCHEMA,STORAGE_KEY,MAX_FILE_BYTES,MAX_FRAMES,MAX_RUNS,MAX_SAVED,DEFAULT_PROGRAM,DEFAULT_MASK,DEFAULT_BUDGET,
    validateProgram,validateRequest,validateCurve,validateMask,validateBudget,curveValue,maskValue,maskPreview,timeline,parsePoints,parseHandoffs,requestIdentity,
    experiment,parseExperiment,requestForWorkspace,LatestPreview,boundedFrames,safePreviewSource,saveLocal}
  root.__flexDiffusionTrajectoryProgramTest=API
  if(typeof module!=="undefined"&&module.exports)module.exports=API
  if(typeof document==="undefined")return

  function install(){
    const sampler=document.querySelector("#sampler_name"),steps=document.querySelector("#num_inference_steps"),backend=document.querySelector("#backend")
    if(!sampler||!steps||typeof getCurrentUserRequest!=="function"){root.setTimeout(install,100);return}
    if(document.querySelector("#trajectory_program_row"))return
    const row=document.createElement("tr");row.id="trajectory_program_row"
    const heading=document.createElement("td");heading.textContent="Trajectory authoring:";const cell=document.createElement("td");row.append(heading,cell)
    sampler.closest("tr").insertAdjacentElement("afterend",row)
    const fields={},runs=new Map(),taskKeys=new WeakMap();let program=clone(DEFAULT_PROGRAM),currentRun=null,serial=0,presets=[],saved=[],importEpoch=0
    const workspace=()=>root.__flexDiffusionGenerationWorkspace,backendName=()=>backend?.value||"ed_classic"
    function paragraph(text,parent=cell){const p=document.createElement("p");p.textContent=text;parent.append(p);return p}
    function field(name,label,type="text",values=null,parent=cell){
      const box=document.createElement("div");box.style.cssText="display:grid;grid-template-columns:minmax(120px,1fr) minmax(120px,1.5fr);gap:8px;margin:7px 0;max-width:680px"
      const title=document.createElement("label");title.htmlFor="trajectory_program_"+name;title.textContent=label
      const input=document.createElement(values?"select":type==="textarea"?"textarea":"input");input.id=title.htmlFor
      if(values)for(const value of values)input.add(new Option(value,value))
      else if(type!=="textarea")input.type=type
      if(type==="textarea")input.rows=10
      input.style.minWidth="0";input.style.boxSizing="border-box";input.style.width=type==="checkbox"?"auto":"100%"
      box.append(title,input);parent.append(box);fields[name]=input;return input
    }
    function button(name,label,action,parent=cell){const b=document.createElement("button");b.id="trajectory_program_"+name;b.type="button";b.textContent=label;b.style.margin="4px";b.onclick=()=>checked(action);parent.append(b);fields[name]=b;return b}
    function details(label,parent=cell){const d=document.createElement("details"),s=document.createElement("summary");s.textContent=label;d.append(s);parent.append(d);return d}
    field("enabled","Enable experimental trajectory program","checkbox")
    const panel=details("Author, compare and inspect");panel.open=true;fields.panel=panel
    paragraph("Classic SD1.x epsilon prediction only. Euler and Heun share one exact sigma schedule. Forks start after completed updates; saved images and latents are not resumable solver checkpoints.",panel)
    field("preset","Recipe","text",["Custom trajectory"],panel)
    field("name","Name","text",null,panel);field("solver","Initial solver","text",["euler","heun"],panel)
    field("handoffs","Handoffs after steps","text",null,panel).placeholder="8:heun, 20:euler"
    for(const key of ["churn","noise_scale"]){field(key,key==="churn"?"Churn curve":"Noise scale curve","text",null,panel);field(key+"_interpolation","Interpolation","text",["linear","hold","smoothstep"],panel)}
    field("noise_seed","Bend-noise seed","number",null,panel);field("noise_memory","Noise memory (0–1)","number",null,panel)
    paragraph("Curves use progress:value pairs, e.g. 0:0, 0.35:18, 0.7:0, 1:0. Progress spans all updates. Handoffs use completed-step:solver. The generation seed is separate from every bend-noise seed.",panel)
    field("branch_enabled","Fork a second trajectory","checkbox",null,panel)
    const bp=details("Branch and spatial exchange",panel);bp.open=true;fields.branch_panel=bp
    field("after_step","Fork after completed step","number",null,bp);field("branch_solver","Branch solver","text",["heun","euler"],bp)
    field("branch_handoffs","Branch handoffs","text",null,bp)
    for(const key of ["churn","noise_scale","exchange"]){const k=key==="exchange"?key:"branch_"+key;field(k,key+" curve","text",null,bp);field(k+"_interpolation","Interpolation","text",["linear","hold","smoothstep"],bp)}
    field("branch_noise_seed","Branch noise seed","number",null,bp);field("branch_noise_memory","Branch noise memory","number",null,bp)
    for(const [k,v]of Object.entries(DEFAULT_MASK)){
      field("mask_"+k,"Region "+k,typeof v==="boolean"?"checkbox":typeof v==="number"?"number":"text",k==="kind"?["uniform","linear","radial","band"]:k==="axis"?["x","y"]:null,bp)
    }
    const intent=paragraph("",panel);fields.intent=intent
    const graph=document.createElement("canvas");graph.id="trajectory_program_graph";graph.width=600;graph.height=130;graph.style.cssText="width:100%;max-width:600px;background:#171c24";graph.setAttribute("aria-label","Trajectory parameter curves");panel.append(graph);fields.graph=graph
    field("update","Inspect planned update","range",null,panel);fields.update.min=1
    const updateLabel=paragraph("",panel);updateLabel.id="trajectory_program_update_label";fields.update_label=updateLabel
    const maskCanvas=document.createElement("canvas");maskCanvas.width=64;maskCanvas.height=64;maskCanvas.id="trajectory_program_mask_preview";maskCanvas.style.cssText="width:128px;height:128px;image-rendering:pixelated";maskCanvas.setAttribute("aria-label","Spatial exchange weights sampled at actual latent grid cell centers");panel.append(maskCanvas);fields.mask_preview=maskCanvas
    const cost=paragraph("",panel);fields.cost=cost
    const limits=details("Explicit execution limits",panel)
    for(const [k,v]of Object.entries(DEFAULT_BUDGET))field(k,k.replaceAll("_"," "),"number",null,limits).value=v
    paragraph("Limits bound laboratory tensors, CPU captures, decoded frame count, denoiser calls and wall time. They do not predict total model VRAM. Keep the required GPU Memory Usage profile. Over-budget requests fail explicitly without reducing dimensions or capture steps. Queue separate single-image tasks for serial comparisons.",limits)
    const advanced=details("Exact program JSON",panel);field("json","Program JSON","textarea",null,advanced)
    button("apply_json","Apply JSON",()=>{setProgram(JSON.parse(fields.json.value));status("Exact program applied; choose the matching main Sampler.")},advanced)
    button("export","Export experiment",exportExperiment,panel);button("import","Import experiment",()=>fields.file.click(),panel)
    field("file","Experiment JSON","file",null,panel).hidden=true;fields.file.accept=".json,application/json"
    button("save","Save locally",()=>{saveLocal(root.localStorage,currentExperiment());refreshSaved();status("Saved the explicit prompt, seed and request locally.")},panel)
    field("saved","Saved experiments","text",["Choose a saved experiment"],panel)
    button("load","Load selected",()=>{if(fields.saved.value==="")throw Error("Choose a saved experiment");loadExperiment(saved[Number(fields.saved.value)])},panel)
    button("remove","Remove selected",()=>{if(fields.saved.value==="")throw Error("Choose a saved experiment");saved.splice(Number(fields.saved.value),1);root.localStorage.setItem(STORAGE_KEY,JSON.stringify(saved));refreshSaved()},panel)
    paragraph("Local saves include your prompt. Export creates editable JSON. Loading a recipe never queues generation; use the normal Generate button.",panel)
    const inspector=details("Trajectory frame inspector",panel);inspector.open=true
    field("runs","Experiment run","text",["No trajectory run received"],inspector)
    button("cancel","Cancel this render",cancelRender,inspector).disabled=true
    button("clear","Clear inspector",clearInspector,inspector)
    field("frame","Captured frame","range",null,inspector);fields.frame.min=0;fields.frame.max=0;fields.frame.value=0;fields.frame.disabled=true
    fields.frame_label=paragraph("",inspector);fields.frame_label.id="trajectory_program_frame_label"
    fields.image=document.createElement("div");fields.image.id="trajectory_program_image";inspector.append(fields.image)
    fields.observation=document.createElement("pre");fields.observation.id="trajectory_program_observation";fields.observation.style.cssText="white-space:pre-wrap;max-height:220px;overflow:auto";inspector.append(fields.observation)
    paragraph("Only received observations appear here. One frame decodes at a time. The inspector retains at most 64 frame references per run and six runs. Its cap never changes server capture requests. Clear releases this inspector; the ordinary gallery is unchanged.",inspector)
    fields.status=paragraph("");fields.status.id="trajectory_program_status";fields.status.setAttribute("role","status");fields.status.setAttribute("aria-live","polite")
    function status(text){fields.status.textContent=text}
    function checked(action){try{return action()}catch(e){status(e.message||String(e))}}
    function numeric(k){return fields[k].value.trim()===""?NaN:Number(fields[k].value)}
    function readBudget(){return validateBudget(Object.fromEntries(Object.keys(DEFAULT_BUDGET).map(k=>[k,numeric(k)])))}
    function read(){
      const p={...clone(DEFAULT_PROGRAM),enabled:true,name:fields.name.value,solver:fields.solver.value,handoffs:parseHandoffs(fields.handoffs.value,Number(steps.value)),noise_seed:numeric("noise_seed"),noise_memory:numeric("noise_memory")}
      for(const k of ["churn","noise_scale"])p[k]=parsePoints(fields[k].value,fields[k+"_interpolation"].value,0,k==="churn"?100:4,k)
      if(fields.branch_enabled.checked){
        const b={after_step:numeric("after_step"),solver:fields.branch_solver.value,noise_seed:numeric("branch_noise_seed"),noise_memory:numeric("branch_noise_memory"),mask:{}}
        b.handoffs=parseHandoffs(fields.branch_handoffs.value,Number(steps.value),b.after_step)
        for(const k of ["churn","noise_scale","exchange"]){const f=k==="exchange"?k:"branch_"+k;b[k]=parsePoints(fields[f].value,fields[f+"_interpolation"].value,0,k==="churn"?100:k==="noise_scale"?4:1,k)}
        for(const [k,v]of Object.entries(DEFAULT_MASK))b.mask[k]=typeof v==="boolean"?fields["mask_"+k].checked:typeof v==="number"?numeric("mask_"+k):fields["mask_"+k].value
        p.branch=b
      }
      return validateProgram(p,Number(steps.value))
    }
    function setProgram(p){
      program=validateProgram(p,Number(steps.value));p=program
      for(const k of ["name","solver","noise_seed","noise_memory"])fields[k].value=p[k]
      fields.handoffs.value=p.handoffs.map(h=>h.after_step+":"+h.solver).join(", ")
      for(const k of ["churn","noise_scale"]){fields[k].value=p[k].points.map(q=>q.at+":"+q.value).join(", ");fields[k+"_interpolation"].value=p[k].interpolation}
      fields.branch_enabled.checked=!!p.branch
      const b=p.branch||validateProgram({...DEFAULT_PROGRAM,branch:{after_step:Math.min(8,Number(steps.value)-1)}},Number(steps.value)).branch
      fields.after_step.value=b.after_step
      for(const k of ["solver","noise_seed","noise_memory"])fields["branch_"+k].value=b[k]
      fields.branch_handoffs.value=b.handoffs.map(h=>h.after_step+":"+h.solver).join(", ")
      for(const k of ["churn","noise_scale","exchange"]){const f=k==="exchange"?k:"branch_"+k;fields[f].value=b[k].points.map(q=>q.at+":"+q.value).join(", ");fields[f+"_interpolation"].value=b[k].interpolation}
      for(const [k,v]of Object.entries(b.mask)){if(typeof v==="boolean")fields["mask_"+k].checked=v;else fields["mask_"+k].value=v}
      paint(p)
    }
    function paint(p){
      const total=Number(steps.value),updates=timeline(p,total);fields.branch_panel.hidden=!p.branch
      fields.update.max=total;fields.update.value=Math.max(1,Math.min(total,Number(fields.update.value)||1))
      const u=updates[Number(fields.update.value)-1]
      fields.update_label.textContent="Update "+u.update+" ("+u.completed_before+" completed): "+u.solver.toUpperCase()+"; churn "+u.churn.toFixed(3)+"; noise "+u.noise_scale.toFixed(3)+(u.branch_solver?"; branch "+u.branch_solver.toUpperCase()+"; exchange "+u.exchange.toFixed(3):"")
      fields.json.value=JSON.stringify(p,null,2)
      const context=graph.getContext("2d");context.clearRect(0,0,600,130)
      for(const [k,color,scale]of [["churn","#e8b867",100],["noise_scale","#8dc9fa",4],["exchange","#e998cf",1]]){
        context.beginPath();context.strokeStyle=color;context.lineWidth=2
        updates.forEach((q,i)=>{const x=8+i/Math.max(1,total-1)*584,y=120-q[k]/scale*110;if(i)context.lineTo(x,y);else context.moveTo(x,y)});context.stroke()
      }
      const x=8+(u.update-1)/Math.max(1,total-1)*584;context.beginPath();context.strokeStyle="#ffffff80";context.moveTo(x,0);context.lineTo(x,130);context.stroke()
      maskCanvas.hidden=!p.branch
      if(p.branch){
        const request=originalRequest(),width=Number(request.reqBody.width)/8,height=Number(request.reqBody.height)/8,previewMask=maskPreview(p.branch.mask,width,height)
        maskCanvas.width=previewMask.width;maskCanvas.height=previewMask.height;maskCanvas.style.height=(128*previewMask.height/previewMask.width)+"px"
        const mc=maskCanvas.getContext("2d"),image=mc.createImageData(previewMask.width,previewMask.height)
        previewMask.values.forEach((weight,i)=>{const v=Math.round(255*weight);image.data.set([v,v,v,255],i*4)});mc.putImageData(image,0,0)
        maskCanvas.title=(previewMask.sampled?"Sampled ":"Exact ")+width+" × "+height+" latent-cell mask"
      }
      const evaluations=updates.reduce((n,q)=>n+(q.solver==="heun"&&q.update<total?2:1)+(q.branch_solver?(q.branch_solver==="heun"&&q.update<total?2:1):0),0)
      cost.textContent="Planned denoiser evaluations: "+evaluations+". Orange: churn / 100; blue: noise scale / 4; pink: exchange. "+(p.branch?"The region weights a compatible latent exchange; model attention is not spatially isolated. ":"")+"Requested resolution and generation seed remain unchanged."
    }
    function update(){
      row.style.display=workspace()==="sampler"?"":"none";panel.style.display=fields.enabled.checked?"":"none"
      if(workspace()!=="sampler")preview.clear()
      try{program=read();readBudget();paint(program);status(fields.enabled.checked?"Experimental trajectory enabled in Sampler Lab. Use Generate to run.":"Trajectory authoring is off.")}catch(e){status(e.message)}
    }
    const originalRequest=getCurrentUserRequest
    getCurrentUserRequest=function(...args){
      const task=originalRequest.apply(this,args),active=workspace()==="sampler"&&fields.enabled.checked
      return requestForWorkspace(task,{workspace:workspace(),enabled:fields.enabled.checked,program:active?read():null,budget:active?readBudget():null,backend:backendName()})
    }
    function currentExperiment(){
      if(workspace()!=="sampler"||!fields.enabled.checked)throw Error("Enable authoring in Sampler Lab first")
      const task=getCurrentUserRequest()
      if(typeof getPrompts==="function"){const prompts=getPrompts();if(prompts.length!==1)throw Error("Use one resolved prompt per experiment");task.reqBody.prompt=prompts[0]}
      return experiment(task.reqBody,backendName())
    }
    if(typeof restoreTaskToUI==="function"){
      const originalRestore=restoreTaskToUI
      restoreTaskToUI=function(...args){const result=originalRestore.apply(this,args)
        if(!args[0]?.reqBody||args[1]?.includes("trajectory_program"))return result
        const p=args[0].reqBody.trajectory_program;fields.enabled.checked=!!p?.enabled;if(p)setProgram(p)
        const budget=validateBudget(args[0].reqBody.trajectory_budget);for(const[k,v]of Object.entries(budget))fields[k].value=v
        update();return result}
    }
    function loadExperiment(e){
      e=parseExperiment(JSON.stringify(e),backendName())
      if(typeof restoreTaskToUI!=="function")throw Error("Request restore is unavailable")
      restoreTaskToUI({reqBody:e.request,seed:e.request.seed,numOutputsTotal:1,batchCount:1,batchesDone:0})
      fields.enabled.checked=true;setProgram(e.request.trajectory_program);update();status("Experiment loaded with recorded seed and dimensions. No task was queued.")
    }
    function exportExperiment(){
      const e=currentExperiment(),run=runs.get(currentRun)
      if(run && requestIdentity(run.request)===requestIdentity(e.request)) {
        e.observations=run.frames.map(({step,representation,metadata,status})=>({step,representation,metadata,status}))
        if(run.samplingMetadata)e.sampling_metadata=clone(run.samplingMetadata)
        if(run.progress)e.trajectory_progress=clone(run.progress)
      }
      const blob=new Blob([JSON.stringify(e,null,2)],{type:"application/json"})
      if(blob.size>MAX_FILE_BYTES)throw Error("Experiment exceeds 1 MiB")
      const name=e.request.trajectory_program.name.replace(/[^A-Za-z0-9_-]+/g,"-").slice(0,70)+".trajectory.json"
      if(typeof saveAs==="function")saveAs(blob,name)
      else{const url=URL.createObjectURL(blob),link=document.createElement("a");link.href=url;link.download=name;link.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}
      status("Exported the exact request; captured images remain in the normal gallery.")
    }
    function refreshSaved(){
      try{saved=JSON.parse(root.localStorage.getItem(STORAGE_KEY)||"[]")}catch(_){saved=[]}
      if(!Array.isArray(saved))saved=[];saved=saved.slice(0,MAX_SAVED)
      fields.saved.replaceChildren(new Option("Choose a saved experiment",""),...saved.map((e,i)=>new Option(e?.request?.trajectory_program?.name||"Invalid experiment",String(i))))
    }
    fields.file.onchange=async()=>{const epoch=++importEpoch;try{const file=fields.file.files[0];if(!file)return;if(file.size>MAX_FILE_BYTES)throw Error("Experiment exceeds 1 MiB")
      const text=await file.text();if(epoch===importEpoch)loadExperiment(parseExperiment(text,backendName()))
      }catch(e){if(epoch===importEpoch)status(e.message)}finally{if(epoch===importEpoch)fields.file.value=""}}
    fields.preset.onchange=()=>checked(()=>{const p=presets.find(x=>x.id===fields.preset.value);if(!p)return
      if(Number(steps.value)!==p.evaluation.steps)throw Error("Set Inference Steps to "+p.evaluation.steps+" explicitly before loading this recipe.")
      setProgram(p.program);intent.textContent=p.intent+" Artistic outcome remains unqualified until model inference.";status("Recipe loaded; model, generation seed and dimensions were preserved.")})
    function imageLoader(frame,signal){
      return new Promise((resolve,reject)=>{const image=new Image();let settled=false
        const finish=error=>{if(settled)return;settled=true;image.onload=image.onerror=null;signal.removeEventListener("abort",abort);if(error){image.src="";reject(error)}else resolve(image)}
        const abort=()=>finish(Error("Preview decode cancelled"));signal.addEventListener("abort",abort,{once:true})
        image.onload=()=>image.naturalWidth*image.naturalHeight>16777216?finish(Error("Preview exceeds the 16 megapixel inspection limit")):finish()
        image.onerror=()=>finish(Error("Preview image could not be decoded"))
        try{if(signal.aborted)abort();else image.src=safePreviewSource(frame.src,root.location.href)}catch(e){finish(e)}
      })
    }
    const preview=new LatestPreview(imageLoader,image=>{image.remove();image.src=""})
    function inspect(){
      const run=runs.get(currentRun),frames=run?.frames||[]
      fields.cancel.disabled=!run?.task?.isProcessing||!!run?.cancelled;fields.frame.disabled=!frames.length;fields.frame.max=Math.max(0,frames.length-1)
      if(!frames.length){
        preview.clear();fields.image.replaceChildren();fields.frame_label.textContent=run?.progress?"Numerical trajectory observation received; no decoded frame at this boundary":"No captured frame received"
        fields.observation.textContent=run?JSON.stringify({trajectory_observation:run.progress||null,sampling_metadata:run.samplingMetadata||null},null,2):"";return
      }
      const i=Math.min(Number(fields.frame.value)||0,frames.length-1),f=frames[i];fields.frame.value=i
      fields.frame_label.textContent=(i+1)+"/"+frames.length+"; completed boundary "+f.step+"; "+f.representation+(run.omitted?"; "+run.omitted+" references omitted by inspector cap":"")
      fields.observation.textContent=JSON.stringify({step:f.step,representation:f.representation,status:f.status,...f.metadata,trajectory_observation:run.progress||null,sampling_metadata:run.samplingMetadata||null},null,2)
      if(workspace()!=="sampler")return
      preview.show(f,image=>{image.alt="Trajectory boundary "+f.step+", "+f.representation;image.style.cssText="display:block;max-width:100%;max-height:480px;width:auto;height:auto";fields.image.replaceChildren(image)},e=>status(e.message))
    }
    function receive(event,complete){
      const {task,reqBody,stepUpdate}=event.detail||{};if(!task||!reqBody?.trajectory_program?.enabled)return
      let key=taskKeys.get(task)
      if(!key){key=String(++serial);taskKeys.set(task,key);runs.set(key,{task,request:validateRequest(reqBody),frames:[],omitted:0,cancelled:false,progress:null,samplingMetadata:null});while(runs.size>MAX_RUNS)runs.delete(runs.keys().next().value);currentRun=key}
      const run=runs.get(key);if(!run||run.cancelled)return
      if(stepUpdate?.trajectory_observation)run.progress=clone(stepUpdate.trajectory_observation)
      if(stepUpdate?.sampling_metadata)run.samplingMetadata=clone(stepUpdate.sampling_metadata)
      const next=boundedFrames(stepUpdate?.output,reqBody)
      if(complete){run.frames=next.frames;run.omitted=next.omitted}
      else if(next.frames[0]){const f=next.frames[0];f.step=Number(stepUpdate.step??f.step);f.representation="live_preview";run.frames=[...run.frames.filter(x=>x.step!==f.step||x.representation!=="live_preview"),f].slice(-MAX_FRAMES)}
      fields.runs.replaceChildren(...Array.from(runs,([id,r])=>new Option(r.request.trajectory_program.name+"; seed "+r.request.seed+"; run "+id,id)));fields.runs.value=currentRun
      if(currentRun===key)inspect()
    }
    function cancelRender(){
      const run=runs.get(currentRun);if(!run?.task?.isProcessing)return
      if(typeof abortTask!=="function")throw Error("Normal task cancellation is unavailable")
      run.cancelled=true;preview.clear();abortTask(run.task);fields.cancel.disabled=true;status("Cancellation requested for this experiment only; the current model evaluation may finish first.")
    }
    function clearInspector(){++importEpoch;preview.clear();runs.clear();currentRun=null;fields.runs.replaceChildren(new Option("No trajectory run received",""));inspect();status("Inspector cleared; existing generation tasks and gallery images were preserved.")}
    fields.runs.onchange=()=>{currentRun=fields.runs.value;fields.frame.value=0;inspect()};fields.frame.oninput=inspect
    document.addEventListener("on_task_step",e=>receive(e,false));document.addEventListener("on_render_task_success",e=>receive(e,true))
    document.addEventListener("on_render_task_fail",e=>{if(e.detail?.reqBody?.trajectory_program?.enabled){inspect();status("Trajectory task failed or stopped; inspect its ordinary task error and retained observations.")}})
    row.addEventListener("input",e=>{if(!["json","frame","saved","runs","file","preset"].some(k=>e.target===fields[k]))update()})
    row.addEventListener("change",e=>{if(!["json","frame","saved","runs","file","preset"].some(k=>e.target===fields[k]))update()})
    sampler.addEventListener("change",update);steps.addEventListener("input",update);backend?.addEventListener("change",update)
    document.addEventListener("tabClick",()=>root.setTimeout(()=>{update();inspect()},0))
    if(typeof taskConfigSetup!=="undefined")taskConfigSetup.taskConfig.trajectory_program={label:"Trajectory program (experimental)",visible:({reqBody})=>!!reqBody?.trajectory_program?.enabled,value:({reqBody})=>reqBody.trajectory_program.name}
    root.__flexDiffusionTrajectoryProgramUI={read,set:setProgram,loadExperiment,currentExperiment,inspect,clear:clearInspector}
    refreshSaved();setProgram(DEFAULT_PROGRAM);update()
    if(typeof fetch==="function")fetch("/media/trajectory-program-presets.json").then(r=>{if(!r.ok)throw Error("Preset bank unavailable");return r.json()}).then(bank=>{
      if(bank.schema!==PRESET_SCHEMA||!Array.isArray(bank.recipes)||bank.recipes.length>32)throw Error("Invalid preset bank")
      presets=bank.recipes.map(p=>{validateProgram(p.program,p.evaluation.steps);return p})
      fields.preset.replaceChildren(new Option("Custom trajectory",""),...presets.map(p=>new Option(p.name,p.id)))
    }).catch(e=>{intent.textContent=e.message})
  }
  install()
})(typeof window!=="undefined"?window:globalThis)
