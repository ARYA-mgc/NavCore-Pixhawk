% runAllVerification Run MATLAB tests, UAV Toolbox scenario tuning, RL PPO, and prebuilt app prep.

rootDir = fileparts(mfilename("fullpath"));
addpath(rootDir);
addpath(fullfile(rootDir, "src"));
addpath(fullfile(rootDir, "tuning"));
addpath(fullfile(rootDir, "tests"));

fprintf("=== Step 1: MATLAB Unit & UAV Toolbox Tests ===\n");
testResults = runtests(fullfile(rootDir, "tests", "TestNavCoreSuite.m"));
disp(table(testResults));
assert(all([testResults.Passed]), "One or more MATLAB unit tests failed.");

fprintf("\n=== Step 2: Optimization-Based Tuning (allanvar + fmincon + UAV Toolbox) ===\n");
tunedCfg = tuneNavCoreParameters();
disp(tunedCfg);

fprintf("\n=== Step 3: Multi-Toolbox RL PPO + SysID + Control + SDI Verification ===\n");
rlSummary = tuneAndTestRLSystem();
disp(rmfield(rlSummary, ["identifiedPlant", "ctrlPid", "rlEnv", "rlAgent", "scenario"]));

fprintf("\n=== Step 4: Prepare Prebuilt MATLAB App Session & Run UAV Scenario Designer ===\n");
appArtifacts = launchPrebuiltApps(OpenApps=false);
fprintf("Saved prebuilt app workspace to: %s\n", appArtifacts.sessionMat);
fprintf("Saved UAV Scenario Designer session to: %s\n", appArtifacts.uavSessionMat);
disp(appArtifacts.appReport);

fprintf("\nAll MATLAB toolboxes, prebuilt app session prep, testing, and tuning PASSED.\n");
