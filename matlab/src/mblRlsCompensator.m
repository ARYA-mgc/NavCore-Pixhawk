function [mbl, residualCorr, cusumStat] = mblRlsCompensator(mbl, mode, velNed, accelBody, gyroBody, targetRes)
% mblRlsCompensator Online Model-Based Learning RLS dynamics compensator and CUSUM monitor.
%   [mbl, residualCorr, cusumStat] = mblRlsCompensator(mbl, mode, velNed, accelBody, gyroBody, targetRes)
%   supports "init", "predict", and "update" operations.

    arguments
        mbl struct = struct()
        mode (1, 1) string = "init"
        velNed (3, 1) double = zeros(3, 1)
        accelBody (3, 1) double = zeros(3, 1)
        gyroBody (3, 1) double = zeros(3, 1)
        targetRes (3, 1) double = zeros(3, 1)
    end

    residualCorr = zeros(3, 1);
    cusumStat = 0.0;

    switch mode
        case "init"
            mbl = struct( ...
                "weights", zeros(3, 7), ...
                "P", eye(7) * 5.0, ...
                "lambda", 0.995, ...
                "cusumPos", 0.0, ...
                "cusumDrift", 0.5, ...
                "lastErrNorm", 0.0, ...
                "updates", 0 ...
            );

        case "predict"
            phi = buildFeatures(velNed, accelBody, gyroBody);
            residualCorr = min(max(mbl.weights * phi, -1.5), 1.5);
            cusumStat = mbl.cusumPos;

        case "update"
            phi = buildFeatures(velNed, accelBody, gyroBody);
            target = min(max(targetRes, -5.0), 5.0);
            pred = mbl.weights * phi;
            err = target - pred;

            pPhi = mbl.P * phi;
            denom = mbl.lambda + phi' * pPhi;
            kGain = pPhi / max(denom, 1.0e-8);
            mbl.weights = min(max(mbl.weights + err * kGain', -2.0), 2.0);
            mbl.P = (mbl.P - kGain * pPhi') / mbl.lambda;
            trP = trace(mbl.P);
            if trP > 100.0
                mbl.P = mbl.P * (100.0 / trP);
            end

            errNorm = norm(err);
            mbl.lastErrNorm = errNorm;
            mbl.cusumPos = max(0.0, mbl.cusumPos + errNorm - mbl.cusumDrift);
            mbl.updates = mbl.updates + 1;
            residualCorr = min(max(mbl.weights * phi, -1.5), 1.5);
            cusumStat = mbl.cusumPos;

        otherwise
            error("mblRlsCompensator:InvalidMode", "Mode must be init, predict, or update.");
    end
end

function phi = buildFeatures(velNed, accelBody, gyroBody)
    speed = min(norm(velNed), 30.0);
    phi = [ ...
        velNed(1); ...
        velNed(2); ...
        velNed(3); ...
        accelBody(1) * 0.1; ...
        accelBody(2) * 0.1; ...
        norm(gyroBody); ...
        speed * 0.1 ...
    ];
end
