"use strict"
// Genuine Chromium Canvas/form/request integration; missing browser is a hard failure.
const http=require("node:http"),fs=require("node:fs"),path=require("node:path"),os=require("node:os"),cp=require("node:child_process"),assert=require("node:assert/strict")
const root=path.resolve(__dirname,".."),profile=fs.mkdtempSync(path.join(os.tmpdir(),"flexdiffusion-browser-"))
const candidates=[process.env.CHROME_BIN,process.env.CHROME_PATH,"/usr/bin/google-chrome","/usr/bin/google-chrome-stable","/usr/bin/chromium","/usr/bin/chromium-browser",process.env.PROGRAMFILES&&path.join(process.env.PROGRAMFILES,"Google/Chrome/Application/chrome.exe")].filter(Boolean)
const browser=candidates.find(name=>fs.existsSync(name))
if(!browser){fs.rmSync(profile,{recursive:true,force:true});throw Error("A real Chrome/Chromium executable is required; set CHROME_BIN. No browser checks were skipped.")}
const server=http.createServer((req,res)=>{
  const pathname=new URL(req.url,"http://127.0.0.1").pathname
  const relative=pathname.startsWith("/media/")?"/ui"+pathname:pathname
  const target=path.resolve(root,"."+relative)
  if(target!==root&&!target.startsWith(root+path.sep)){res.writeHead(403);res.end();return}
  fs.readFile(target,(error,data)=>{if(error){res.writeHead(404);res.end("not found");return}
    res.setHeader("Content-Type",target.endsWith(".js")?"text/javascript":target.endsWith(".json")?"application/json":"text/html");res.end(data)})
})
server.listen(0,"127.0.0.1",()=>{
  const port=server.address().port,url="http://127.0.0.1:"+port+"/tests/fixtures/trajectory-program.html"
  const args=["--headless","--no-sandbox","--disable-gpu","--disable-dev-shm-usage","--no-first-run","--no-default-browser-check","--user-data-dir="+profile,"--virtual-time-budget=12000","--dump-dom",url]
  if(process.env.FLEXDIFFUSION_BROWSER_SCREENSHOT){
    const screenshot=path.resolve(process.env.FLEXDIFFUSION_BROWSER_SCREENSHOT)
    fs.mkdirSync(path.dirname(screenshot),{recursive:true})
    args.splice(args.length-1,0,"--screenshot="+screenshot,"--window-size=1440,1800")
  }
  const child=cp.spawn(browser,args,{stdio:["ignore","pipe","pipe"]});let output="",errors=""
  child.stdout.on("data",chunk=>{output+=chunk});child.stderr.on("data",chunk=>{errors+=chunk})
  const timer=setTimeout(()=>{child.kill();},45000)
  function finish(error){
    clearTimeout(timer);server.close();fs.rmSync(profile,{recursive:true,force:true})
    if(error){console.error(error.stack||error);console.error(errors.slice(-5000));process.exitCode=1}
  }
  child.on("error",finish)
  child.on("close",code=>{
    try{
      assert.equal(code,0,"Chromium exited unsuccessfully")
      const result=output.match(/<pre id="results" data-status="(pass|fail|running)">([\s\S]*?)<\/pre>/)
      assert(result,"Browser results element was not returned")
      assert.equal(result[1],"pass",result[2].replace(/&gt;/g,">").replace(/&lt;/g,"<").replace(/&amp;/g,"&"))
      console.log(result[2].replace(/&gt;/g,">").replace(/&lt;/g,"<").replace(/&amp;/g,"&"));finish()
    }catch(e){finish(e)}
  })
})
