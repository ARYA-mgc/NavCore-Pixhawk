function [state, accepted] = eskf21UpdateSensor(state, sensorType, measurement, auxData)
% eskf21UpdateSensor Apply Joseph-form ESKF update with NIS gating.
%   [state, accepted] = eskf21UpdateSensor(state, sensorType, measurement, auxData)
%   supports "baro", "mag", "gps", "zupt", and "flow" sensor modalities.

    arguments
        state (1, 1) struct
        sensorType (1, 1) string
        measurement (:, 1) double
        auxData (1, 1) struct = struct()
    end

    accepted = false;
    switch sensorType
        case "baro"
            zPred = state.x(3) + state.x(17);
            hMat = zeros(1, 20);
            hMat(1, 3) = 1.0;
            hMat(1, 16) = 1.0;
            rMat = (state.noise.baroStd^2) * state.rBaroScale;
            if abs(measurement(1) - zPred) > 2.0
                rMat = rMat * 5.0;
            end
            [state, accepted] = josephUpdate(state, measurement(1), zPred, hMat, rMat, "baro");

        case "mag"
            tNow = getFieldOr(auxData, "tNow", 0.0);
            magNorm = getFieldOr(auxData, "magNorm", -1.0);
            if magNorm > 0.0
                ratio = abs(magNorm / max(state.calibratedMagNorm, 1.0e-6) - 1.0);
                if ratio > 0.30
                    state.magRejectUntil = tNow + 2.0;
                    state.magGoodCount = 0;
                    return
                end
            end
            if tNow > 0.0 && tNow < state.magRejectUntil
                state.magGoodCount = 0;
                return
            end
            state.magGoodCount = state.magGoodCount + 1;
            if state.magGoodCount < 3
                return
            end

            eul = quatToEulerLocal(state.x(7:10));
            phi = eul(1);
            theta = eul(2);
            yawPred = eul(3);
            hMat = zeros(1, 20);
            cTheta = cos(theta);
            if abs(cTheta) > 1.0e-4
                hMat(1, 8) = sin(phi) / cTheta;
                hMat(1, 9) = cos(phi) / cTheta;
            else
                hMat(1, 9) = 1.0;
            end
            rMat = (state.noise.magStd^2) * state.rMagScale;
            [state, accepted] = josephUpdate(state, measurement(1), yawPred, hMat, rMat, "mag");
            if accepted && magNorm > 0.0
                state.calibratedMagNorm = 0.998*state.calibratedMagNorm + 0.002*magNorm;
            end

        case "gps"
            hdop = getFieldOr(auxData, "hdop", 1.0);
            if hdop > 5.0
                return
            end
            if ~state.gpsOrigin.isSet
                state.gpsOrigin.lat = measurement(1);
                state.gpsOrigin.lon = measurement(2);
                state.gpsOrigin.alt = measurement(3);
                state.gpsOrigin.isSet = true;
            end
            rEarth = 6371000.0;
            dLat = deg2rad(measurement(1) - state.gpsOrigin.lat);
            dLon = deg2rad(measurement(2) - state.gpsOrigin.lon);
            latRef = deg2rad(state.gpsOrigin.lat);
            zNed = [ ...
                dLat * rEarth; ...
                dLon * rEarth * cos(latRef); ...
                -(measurement(3) - state.gpsOrigin.alt) ...
            ];
            hMat = zeros(3, 20);
            hMat(1:3, 1:3) = eye(3);
            gpsStd = state.noise.gpsPosStd * max(hdop, 0.5);
            rMat = diag([gpsStd^2, gpsStd^2, 4.0*gpsStd^2]) * state.rGpsScale;
            [state, accepted] = josephUpdate(state, zNed, state.x(1:3), hMat, rMat, "gps");

        case "zupt"
            hMat = zeros(3, 20);
            hMat(1:3, 4:6) = eye(3);
            rMat = eye(3) * (0.01^2);
            [state, accepted] = josephUpdate(state, zeros(3, 1), state.x(4:6), hMat, rMat, "zupt");

        case "flow"
            rBn = quatToDcmLocal(state.x(7:10));
            vBody = rBn' * state.x(4:6);
            hMat = zeros(2, 20);
            hMat(:, 4:6) = rBn(1:3, 1:2)';
            hMat(:, 7:9) = skewLocal(vBody);
            quality = max(getFieldOr(auxData, "quality", 200.0), 1.0);
            rMat = eye(2) * ((state.noise.flowStd^2) * 100.0 / quality);
            [state, accepted] = josephUpdate(state, measurement(1:2), vBody(1:2), hMat, rMat, "flow");

        otherwise
            error("eskf21UpdateSensor:InvalidSensor", "Unsupported sensorType: %s", sensorType);
    end
end

function [state, accepted] = josephUpdate(state, z, zPred, hMat, rMat, srcName)
    accepted = false;
    y = z - zPred;
    m = numel(y);
    if srcName == "mag"
        y(1) = atan2(sin(y(1)), cos(y(1)));
    end

    pMat = state.U' * state.U;
    sMat = hMat*pMat*hMat' + rMat;
    [rChol, flag] = chol(0.5*(sMat + sMat'));
    if flag ~= 0
        return
    end
    nis = floatValue(y' * (rChol \ (rChol' \ y)));
    if isfield(state.nisEma, srcName)
        state.nisEma.(srcName) = 0.9*state.nisEma.(srcName) + 0.1*(nis / max(m, 1));
    end

    chi2Table = [3.841, 5.991, 7.815, 9.488, 11.070];
    thresh = chi2Table(min(m, 5));
    if nis > thresh
        return
    end

    kGain = pMat * hMat' * (rChol \ (rChol' \ eye(m)));
    dx = kGain * y;
    state = injectError(state, dx);

    iKh = eye(20) - kGain*hMat;
    pNew = iKh*pMat*iKh' + kGain*rMat*kGain';
    pNew = 0.5*(pNew + pNew') + eye(20)*1.0e-12;
    [uNew, cholErr] = chol(pNew, "upper");
    if cholErr == 0
        state.U = uNew;
    end
    accepted = true;
end

function state = injectError(state, dx)
    state.x(1:3) = state.x(1:3) + dx(1:3);
    state.x(4:6) = state.x(4:6) + dx(4:6);
    dq = [1.0; 0.5*dx(7); 0.5*dx(8); 0.5*dx(9)];
    dq = dq / norm(dq);
    qCur = state.x(7:10);
    qNew = [ ...
        qCur(1)*dq(1) - qCur(2)*dq(2) - qCur(3)*dq(3) - qCur(4)*dq(4); ...
        qCur(1)*dq(2) + qCur(2)*dq(1) + qCur(3)*dq(4) - qCur(4)*dq(3); ...
        qCur(1)*dq(3) - qCur(2)*dq(4) + qCur(3)*dq(1) + qCur(4)*dq(2); ...
        qCur(1)*dq(4) + qCur(2)*dq(3) - qCur(3)*dq(2) + qCur(4)*dq(1) ...
    ];
    state.x(7:10) = qNew / norm(qNew);
    state.x(11:13) = min(max(state.x(11:13) + dx(10:12), -2.0), 2.0);
    state.x(14:16) = min(max(state.x(14:16) + dx(13:15), -0.1), 0.1);
    state.x(17) = min(max(state.x(17) + dx(16), -15.0), 15.0);
    state.x(18) = state.x(18) + dx(17);
    state.x(19) = state.x(19) + dx(18);
    state.x(20:21) = min(max(state.x(20:21) + dx(19:20), -25.0), 25.0);
end

function val = getFieldOr(s, name, defaultVal)
    if isfield(s, name)
        val = s.(name);
    else
        val = defaultVal;
    end
end

function v = floatValue(x)
    v = double(x(1));
end

function eul = quatToEulerLocal(q)
    q = q / norm(q);
    w = q(1);
    x = q(2);
    y = q(3);
    z = q(4);
    roll = atan2(2.0*(w*x + y*z), 1.0 - 2.0*(x*x + y*y));
    pitch = asin(max(-1.0, min(1.0, 2.0*(w*y - z*x))));
    yaw = atan2(2.0*(w*z + x*y), 1.0 - 2.0*(y*y + z*z));
    eul = [roll; pitch; yaw];
end

function rMat = quatToDcmLocal(q)
    q = q / norm(q);
    w = q(1);
    x = q(2);
    y = q(3);
    z = q(4);
    rMat = [ ...
        1.0 - 2.0*(y*y + z*z), 2.0*(x*y - w*z), 2.0*(x*z + w*y); ...
        2.0*(x*y + w*z), 1.0 - 2.0*(x*x + z*z), 2.0*(y*z - w*x); ...
        2.0*(x*z - w*y), 2.0*(y*z + w*x), 1.0 - 2.0*(x*x + y*y) ...
    ];
end

function s2 = skewLocal(v)
    s2 = [ ...
        0.0, -v(3), v(2); ...
        v(3), 0.0, -v(1) ...
    ];
end
