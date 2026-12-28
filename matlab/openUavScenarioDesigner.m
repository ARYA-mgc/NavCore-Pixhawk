% openUavScenarioDesigner Load NavCore scenario into UAV Scenario Designer and simulate.

rootDir = fileparts(mfilename("fullpath"));
addpath(rootDir);
addpath(fullfile(rootDir, "src"));
addpath(fullfile(rootDir, "tuning"));

sessionMat = fullfile(rootDir, "navcore_prebuilt_workspace.mat");
if ~isfile(sessionMat)
    launchPrebuiltApps(App="none", OpenApps=false);
end

load(sessionMat, "navcoreScenario");
navcoreAppReport = runUavScenarioDesignerApp(OpenApp=true, AutoSimulateApp=true);

fprintf("Loaded navcore_uav_session.mat and started simulation inside UAV Scenario Designer.\n");
fprintf("Records=%d | GPSFixes=%d | ESKF21+MBL+RL RMSE=%.3f m (vs DR=%.3f m)\n", ...
    navcoreAppReport.numRecords, navcoreAppReport.gpsFixCount, ...
    navcoreAppReport.eskfMblRlRmseM, navcoreAppReport.drRmseM);
