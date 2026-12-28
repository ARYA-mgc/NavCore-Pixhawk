% openRLDesigner Prepare NavCore UAV ESKF+MBL RL environment and open RL Designer app.
% Run this script directly in MATLAB to import navcoreEnv and navcoreAgent into
% Reinforcement Learning Designer (Import -> Import Environment / Import Agent).

rootDir = fileparts(mfilename("fullpath"));
addpath(rootDir);
addpath(fullfile(rootDir, "src"));
addpath(fullfile(rootDir, "tuning"));

sessionMat = fullfile(rootDir, "navcore_prebuilt_workspace.mat");
if ~isfile(sessionMat)
    launchPrebuiltApps(App="none", OpenApps=false);
end

load(sessionMat, "navcoreEnv", "navcoreAgent", "navcoreScenario");
fprintf("Ready in MATLAB workspace:\n");
fprintf("  - navcoreEnv   : rlFunctionEnv (21-state ESKF + MBL + UAV Toolbox scenario)\n");
fprintf("  - navcoreAgent : rlPPOAgent    (10-D estimator obs -> 5-D adaptive Q/R)\n");
fprintf("  - navcoreScenario : uavScenario\n");
fprintf("Opening Reinforcement Learning Designer...\n");

reinforcementLearningDesigner;
