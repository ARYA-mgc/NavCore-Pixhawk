function state = eskf21Predict(state, accelRaw, gyroRaw, dt, residualAccelNed)
% eskf21Predict Propagate 21-state ESKF using RK4 kinematics and QR square-root covariance.
%   state = eskf21Predict(state, accelRaw, gyroRaw, dt, residualAccelNed) advances
%   nominal state and upper-triangular covariance factor U by time step dt.

    arguments
        state (1, 1) struct
        accelRaw (3, 1) double
        gyroRaw (3, 1) double
        dt (1, 1) double
        residualAccelNed (3, 1) double = zeros(3, 1)
    end

    if dt <= 0.0
        return
    end

    accel = accelRaw - state.x(11:13);
    gyro = gyroRaw - state.x(14:16);

    y = state.x(1:10);
    k1 = stateDerivative(y, accel, gyro, residualAccelNed);
    k2 = stateDerivative(y + 0.5*dt*k1, accel, gyro, residualAccelNed);
    k3 = stateDerivative(y + 0.5*dt*k2, accel, gyro, residualAccelNed);
    k4 = stateDerivative(y + dt*k3, accel, gyro, residualAccelNed);
    yNew = y + (dt / 6.0) * (k1 + 2.0*k2 + 2.0*k3 + k4);

    state.x(1:3) = yNew(1:3);
    state.x(4:6) = yNew(4:6);
    state.x(7:10) = quatNormalize(yNew(7:10));

    tauA = max(state.noise.accelBiasTau, 1.0);
    tauG = max(state.noise.gyroBiasTau, 1.0);
    state.x(11:13) = min(max(state.x(11:13) * (1.0 - dt/tauA), -2.0), 2.0);
    state.x(14:16) = min(max(state.x(14:16) * (1.0 - dt/tauG), -0.1), 0.1);
    state.x(17) = min(max(state.x(17), -15.0), 15.0);
    state.x(18) = state.x(18) + state.x(19) * dt;
    state.x(20:21) = min(max(state.x(20:21), -25.0), 25.0);

    rBn = quatToDcm(state.x(7:10));
    fMat = computeTransitionF(accel, gyro, rBn, dt, tauA, tauG);
    qSqrt = diag(sqrt(max(diag(state.Q) * dt, 0.0)));
    mStack = [state.U * fMat'; qSqrt];
    [~, rQr] = qr(mStack, 0);
    signs = sign(diag(rQr));
    signs(signs == 0.0) = 1.0;
    state.U = rQr .* signs;
    state.stepCount = state.stepCount + 1;
end

function dy = stateDerivative(y, accel, gyro, extraAccelNed)
    dy = zeros(10, 1);
    q = quatNormalize(y(7:10));
    rBn = quatToDcm(q);
    gNed = [0.0; 0.0; 9.80665];
    dy(1:3) = y(4:6);
    dy(4:6) = rBn * accel + gNed + extraAccelNed;
    omega = [0.0; gyro(1); gyro(2); gyro(3)];
    dy(7:10) = 0.5 * quatMult(q, omega);
end

function fMat = computeTransitionF(accel, gyro, rBn, dt, tauA, tauG)
    fMat = eye(20);
    fMat(1:3, 4:6) = eye(3) * dt;
    fMat(4:6, 7:9) = -rBn * skewMat(accel) * dt;
    fMat(4:6, 10:12) = -rBn * dt;
    fMat(7:9, 7:9) = eye(3) - skewMat(gyro) * dt;
    fMat(7:9, 13:15) = -eye(3) * dt;
    fMat(10:12, 10:12) = eye(3) * (1.0 - dt/tauA);
    fMat(13:15, 13:15) = eye(3) * (1.0 - dt/tauG);
    fMat(17, 18) = dt;
end

function qOut = quatNormalize(q)
    n = norm(q);
    if n < 1.0e-12
        qOut = [1.0; 0.0; 0.0; 0.0];
    else
        qOut = q / n;
    end
end

function qOut = quatMult(q1, q2)
    qOut = [ ...
        q1(1)*q2(1) - q1(2)*q2(2) - q1(3)*q2(3) - q1(4)*q2(4); ...
        q1(1)*q2(2) + q1(2)*q2(1) + q1(3)*q2(4) - q1(4)*q2(3); ...
        q1(1)*q2(3) - q1(2)*q2(4) + q1(3)*q2(1) + q1(4)*q2(2); ...
        q1(1)*q2(4) + q1(2)*q2(3) - q1(3)*q2(2) + q1(4)*q2(1) ...
    ];
end

function rMat = quatToDcm(q)
    q = quatNormalize(q);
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

function sMat = skewMat(v)
    sMat = [ ...
        0.0, -v(3), v(2); ...
        v(3), 0.0, -v(1); ...
        -v(2), v(1), 0.0 ...
    ];
end
