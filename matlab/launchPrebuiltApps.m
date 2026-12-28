function artifacts = launchPrebuiltApps(opts)
% launchPrebuiltApps Load NavCore UAV/RL/Control data and open a prebuilt MATLAB app.
%   artifacts = launchPrebuiltApps(App="rl", OpenApps=true) prepares the UAV Toolbox
%   scenario, Reinforcement Learning Designer environment and PPO agent, System
%   Identification plant, PID controller, and Signal Analyzer timetable, then launches
%   the selected prebuilt MATLAB app ("rl", "uav", "pid", "signal", "sdi", or "none").

    arguments
        opts.App (1, 1) string = "rl"
        opts.OpenApps (1, 1) logical = true
        opts.TrajectoryType (1, 1) string = "figure8"
    end

    rootDir = fileparts(mfilename("fullpath"));
    addpath(fullfile(rootDir, "src"));
    addpath(fullfile(rootDir, "tuning"));

    simData = buildUavScenarioSim(TrajectoryType=opts.TrajectoryType, SampleRateHz=50.0, DurationS=20.0);
    rlOut = tuneAndTestRLSystem();

    navcoreScenario = simData.designScenario;
    navcoreTimetable = simData.sensorTimetable;
    navcorePlant = rlOut.identifiedPlant;
    navcorePid = rlOut.ctrlPid;
    navcoreEnv = rlOut.rlEnv;
    navcoreAgent = rlOut.rlAgent;

    sessionMat = fullfile(rootDir, "navcore_prebuilt_workspace.mat");
    save(sessionMat, "navcoreScenario", "navcoreTimetable", "navcorePlant", ...
        "navcorePid", "navcoreEnv", "navcoreAgent");
    navcoreAppReport = runUavScenarioDesignerApp(TrajectoryType=opts.TrajectoryType, OpenApp=false);

    if opts.OpenApps
        switch lower(opts.App)
            case "rl"
                reinforcementLearningDesigner;
            case "uav"
                runUavScenarioDesignerApp(TrajectoryType=opts.TrajectoryType, OpenApp=true, AutoSimulateApp=true);
            case "pid"
                pidTuner(navcorePlant, navcorePid);
            case "signal"
                signalAnalyzer(navcoreTimetable);
            case "sdi"
                Simulink.sdi.view;
            case "none"
                % Prepared workspace file only
            otherwise
                reinforcementLearningDesigner;
        end
    end

    artifacts = struct( ...
        "sessionMat", sessionMat, ...
        "uavSessionMat", navcoreAppReport.sessionPath, ...
        "scenario", navcoreScenario, ...
        "appReport", navcoreAppReport, ...
        "plant", navcorePlant, ...
        "pid", navcorePid, ...
        "env", navcoreEnv, ...
        "agent", navcoreAgent ...
    );
end
