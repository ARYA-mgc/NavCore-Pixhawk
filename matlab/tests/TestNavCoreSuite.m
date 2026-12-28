classdef TestNavCoreSuite < matlab.unittest.TestCase
% TestNavCoreSuite Unit and UAV Toolbox integration tests for ESKF, MBL, and RL.

    methods (TestClassSetup)
        function addSourcePath(~)
            rootDir = fileparts(fileparts(fileparts(mfilename("fullpath"))));
            addpath(fullfile(rootDir, "matlab", "src"));
        end
    end

    methods (Test)
        function testEskfInitAndPositiveDefinite(testCase)
            s = eskf21Init();
            testCase.verifyEqual(numel(s.x), 21);
            testCase.verifyEqual(size(s.U), [20, 20]);
            pMat = s.U' * s.U;
            eigVals = eig(0.5 * (pMat + pMat'));
            testCase.verifyGreaterThan(min(eigVals), 0.0);
        end

        function testEskfHoverGravityAndPredict(testCase)
            s = eskf21Init();
            accelHover = [0.0; 0.0; -9.80665];
            gyroZero = zeros(3, 1);
            for k = 1:100
                s = eskf21Predict(s, accelHover, gyroZero, 0.01);
            end
            testCase.verifyLessThan(norm(s.x(1:3)), 0.05);
            testCase.verifyFalse(any(isnan(s.x)));
        end

        function testBaroMagGpsAndZuptUpdates(testCase)
            s = eskf21Init();
            rng(1);
            accelHover = [0.0; 0.0; -9.80665];
            for k = 1:120
                s = eskf21Predict(s, accelHover, zeros(3, 1), 0.01);
                if mod(k, 5) == 0
                    [s, ~] = eskf21UpdateSensor(s, "baro", -0.5 + 0.05 * randn());
                end
                if mod(k, 3) == 0
                    aux = struct("tNow", k * 0.01, "magNorm", 0.5);
                    [s, ~] = eskf21UpdateSensor(s, "mag", 0.2, aux);
                end
            end
            testCase.verifyLessThan(abs(s.x(3) - (-0.5)), 0.5);

            [s, okGps] = eskf21UpdateSensor(s, "gps", [13.0; 80.0; 50.0], struct("hdop", 1.0));
            testCase.verifyTrue(okGps);

            s.x(4:6) = [2.0; -1.0; 0.5];
            [s, okZupt] = eskf21UpdateSensor(s, "zupt", zeros(3, 1));
            testCase.verifyTrue(okZupt);
            testCase.verifyLessThan(norm(s.x(4:6)), 1.5);
        end

        function testMagDisturbanceRejection(testCase)
            s = eskf21Init();
            for k = 1:20
                s = eskf21Predict(s, [0.0; 0.0; -9.80665], zeros(3, 1), 0.01);
                [s, ~] = eskf21UpdateSensor(s, "mag", 0.0, struct("tNow", k * 0.01, "magNorm", 0.5));
            end
            [s, accepted] = eskf21UpdateSensor(s, "mag", 1.5, struct("tNow", 0.5, "magNorm", 1.2));
            testCase.verifyFalse(accepted);
            testCase.verifyGreaterThan(s.magRejectUntil, 0.5);
        end

        function testMblRlsLearnsResidual(testCase)
            mbl = mblRlsCompensator(struct(), "init");
            rng(12);
            for k = 1:150
                vel = -4.0 + 8.0 * rand(3, 1);
                acc = [0.0; 0.0; -9.81];
                gyr = zeros(3, 1);
                target = -0.25 * vel;
                [mbl, ~, ~] = mblRlsCompensator(mbl, "update", vel, acc, gyr, target);
            end
            [~, pred, ~] = mblRlsCompensator(mbl, "predict", [4.0; -2.0; 0.0], [0.0; 0.0; -9.81], zeros(3, 1));
            testCase.verifyLessThan(norm(pred - [-1.0; 0.5; 0.0]), 0.25);
        end

        function testRlAdaptiveTunerBounds(testCase)
            s = eskf21Init();
            weights = struct( ...
                "W0", 0.1 * ones(16, 10), "b0", zeros(16, 1), ...
                "W1", 0.1 * ones(16, 16), "b1", zeros(16, 1), ...
                "W2", 0.1 * ones(5, 16), "b2", zeros(5, 1) ...
            );
            [s, scales] = rlAdaptiveTuner(s, weights, 0.4, 0.1, 0.2);
            testCase.verifyGreaterThan(scales.qVelScale, 0.2);
            testCase.verifyLessThan(scales.qVelScale, 5.0);
            testCase.verifyGreaterThan(min(eig(s.Q)), -1.0e-12);
        end

        function testUavToolboxScenarioBeatsDeadReckon(testCase)
            simData = buildUavScenarioSim(TrajectoryType="square", SampleRateHz=50.0, DurationS=12.0, ...
                GpsOutageStartS=5.0, GpsOutageEndS=8.0, Seed=9);
            s = eskf21Init();
            s.x(1:3) = simData.posTrue(:, 1);
            s.x(4:6) = simData.velTrue(:, 1);
            s.x(7:10) = simData.quatTrue(:, 1);

            nSteps = numel(simData.tVec);
            posEst = zeros(3, nSteps);
            posEst(:, 1) = s.x(1:3);
            drPos = simData.posTrue(:, 1);
            drVel = simData.velTrue(:, 1);
            posDr = zeros(3, nSteps);
            posDr(:, 1) = drPos;

            for k = 2:nSteps
                dt = simData.dt;
                aIn = simData.accelAerospace(:, k);
                gIn = simData.gyroMeas(:, k);
                drPos = drPos + drVel * dt + 0.5 * (aIn + [0.0; 0.0; 9.80665]) * dt^2;
                drVel = drVel + (aIn + [0.0; 0.0; 9.80665]) * dt;
                posDr(:, k) = drPos;

                s = eskf21Predict(s, aIn, gIn, dt);
                if mod(k, 2) == 0
                    [s, ~] = eskf21UpdateSensor(s, "baro", simData.baroNed(k));
                end
                if simData.gpsValid(k)
                    [s, ~] = eskf21UpdateSensor(s, "gps", simData.gpsLla(:, k));
                end
                posEst(:, k) = s.x(1:3);
            end

            eskfRmse = sqrt(mean(vecnorm(posEst - simData.posTrue, 2, 1).^2));
            drRmse = sqrt(mean(vecnorm(posDr - simData.posTrue, 2, 1).^2));
            testCase.verifyLessThan(eskfRmse, drRmse);
        end

        function testUavScenarioDesignerAppSessionAndSim(testCase)
            outDir = tempname;
            mkdir(outDir);
            cleaner = onCleanup(@() rmdir(outDir, "s"));
            appReport = runUavScenarioDesignerApp( ...
                TrajectoryType="figure8", ...
                DurationS=10.0, ...
                SampleRateHz=50.0, ...
                OpenApp=false, ...
                AutoSimulateApp=false, ...
                SessionPath=fullfile(outDir, "session.mat"), ...
                PlotPath=fullfile(outDir, "plot.png"), ...
                SummaryPath=fullfile(outDir, "summary.json") ...
            );
            testCase.verifyTrue(isfile(appReport.sessionPath));
            testCase.verifyTrue(isfile(appReport.plotPath));
            testCase.verifyEqual(appReport.platformsLoaded, 1);
            testCase.verifyEqual(appReport.sensorsLoaded, 2);
            testCase.verifyGreaterThanOrEqual(appReport.sceneObjectsLoaded, 5);
            testCase.verifyGreaterThan(appReport.numRecords, 400);
            testCase.verifyLessThan(appReport.eskfMblRlRmseM, appReport.drRmseM);
            clear cleaner;
        end
    end
end
