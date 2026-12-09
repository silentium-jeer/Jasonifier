@echo off
setlocal
where cl >nul 2>nul
if errorlevel 1 (
    echo [Jasonifier] MSVC cl.exe not found. Run this from "x64 Native Tools Command Prompt for VS".
    exit /b 1
)
echo [Jasonifier] Building raster.dll...
cl /O2 /LD /openmp /EHsc raster.cpp /Fe:raster.dll
if errorlevel 1 exit /b 1
echo [Jasonifier] Building bc_enc.dll...
cl /O2 /LD /openmp /EHsc bc_enc.cpp /Fe:bc_enc.dll
if errorlevel 1 exit /b 1
del /q raster.obj raster.lib raster.exp bc_enc.obj bc_enc.lib bc_enc.exp 2>nul
echo [Jasonifier] Done! Built raster.dll and bc_enc.dll.
