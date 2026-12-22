param([string]$Root,[int]$Supervisor,[string]$Stop,[double]$LimitMiB=7168)
# WDDM per-process dedicated GPU memory of this loop's own processes, the whole-card total
# from nvidia-smi and whole-machine CPU, about once a second. Creates the stop file when
# either the loop's own total or the whole card reaches the limit.
$ErrorActionPreference='Stop'
$csv=Join-Path $Root 'memory.csv'
while(Get-Process -Id $Supervisor -ErrorAction SilentlyContinue){
 try{
  $owners=@{}
  foreach($p in Get-CimInstance Win32_Process -Filter "Name='searched-produce.exe' OR Name='searched-fit.exe'"){
   if($p.CommandLine -and $p.CommandLine.IndexOf($Root,[StringComparison]::OrdinalIgnoreCase) -ge 0){$owners[[int]$p.ProcessId]=$p.Name}
  }
  $bytes=0L;$pids=@()
  foreach($m in Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory){
   if($m.Name -match '^pid_(\d+)_' -and $owners.ContainsKey([int]$Matches[1])){$bytes+=[long]$m.DedicatedUsage;$pids+=$Matches[1]}
  }
  $cpu=(Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter "Name='_Total'").PercentProcessorTime
  $card=[double](& nvidia-smi --id=0 --query-gpu=memory.used --format=csv,noheader,nounits)
  [IO.File]::AppendAllText($csv,("{0},{1},{2},{3},{4}" -f [datetime]::UtcNow.ToString('o'),$bytes,$cpu,($pids -join '+'),$card)+[Environment]::NewLine)
  if((($bytes/1MB) -ge $LimitMiB -or $card -ge $LimitMiB) -and -not (Test-Path $Stop)){
   [IO.File]::WriteAllText($Stop,("{0} loop {1:N0} MiB card {2:N0} MiB pids {3}" -f [datetime]::UtcNow.ToString('o'),($bytes/1MB),$card,($pids -join '+')))
  }
 }catch{[IO.File]::AppendAllText((Join-Path $Root 'memory.err'),$_.Exception.Message+[Environment]::NewLine)}
 Start-Sleep -Milliseconds 1000
}
