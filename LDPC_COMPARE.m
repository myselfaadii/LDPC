%% ================= PROPER QC-LDPC (4096, 3264) SIMULATION =================

clear all; close all; clc;

%% -------- QC-LDPC PARAMETERS --------
r = 64;              % circulant block size
I = 64;              % column blocks
J = 13;              % row blocks

N = r * I;           % 4096
M = r * J;           % 832
K_target = N - M;    % 3264

R = K_target / N;
fprintf('========================================\n');
fprintf('QC-LDPC Code Parameters:\n');
fprintf('  Code length N = %d\n', N);
fprintf('  Info bits K = %d\n', K_target);
fprintf('  Parity bits M = %d\n', M);
fprintf('  Code rate R = %.4f\n', R);
fprintf('  QC params: r=%d, I=%d, J=%d\n', r, I, J);
fprintf('========================================\n\n');

EbN0_dB = 0:2:8;
numEb = numel(EbN0_dB);

% Adaptive frame count: more frames at high SNR for accurate BER
maxFrames = 1000;        % Same for ALL SNR points
maxBitErrors = 1e6;      % High threshold (won't be reached)

M_mod = 4;
bitsPerSymbol = log2(M_mod);

%% -------- CREATE QC-LDPC MATRIX WITH BETTER STRUCTURE --------
fprintf('Creating QC-LDPC matrix with proper structure...\n');
H_base = create_qc_base_matrix_improved(I, J);
H = expand_qc_matrix(H_base, r);

fprintf('Full H matrix created: %d x %d\n', size(H,1), size(H,2));
verify_ldpc_matrix(H);

%% -------- RESULT ARRAYS --------
BER_ldpc = zeros(1, numEb);
BLER_ldpc = zeros(1, numEb);
Iavg_ldpc = zeros(1, numEb);

%% -------- CHANNEL PARAMETERS --------
Nc_symbols = 256;
Kf = 6;

fprintf('\nChannel: Block Rician, Nc=%d, K=%d\n\n', Nc_symbols, Kf);

%% -------- MAIN SNR LOOP --------
for idx = 1:numEb
    EbN0 = EbN0_dB(idx);
    
    % Adaptive parameters based on SNR
    current_maxFrames = maxFrames;
current_maxBitErrors = maxBitErrors;
    
    EsN0_dB = EbN0 + 10*log10(R * bitsPerSymbol);
    EsN0 = 10^(EsN0_dB/10);
    noiseVar_sym = 1 / (2 * EsN0);
    sigma_noise = sqrt(noiseVar_sym);
    
    bitErrs = 0;
    blockErrs = 0;
    totalBits = 0;
    totalIters = 0;
    frames = 0;
    
    fprintf('--- Eb/N0 = %.1f dB (Es/N0 = %.2f dB) [MaxFrames=%d] ---\n', ...
        EbN0, EsN0_dB, current_maxFrames);
    
    while frames < current_maxFrames && bitErrs < current_maxBitErrors
        frames = frames + 1;
        
        % Generate info bits
        u = randi([0 1], K_target, 1);
        
        % Encode
        cw = qc_ldpc_encode(u, H, K_target);
        
        % QPSK modulation
        symbolsBits = reshape(cw, bitsPerSymbol, []).';
        symInts = bi2de(symbolsBits, 'left-msb');
        txSym = pskmod(symInts, M_mod, pi/4, 'gray');
        
        % Block Rician channel
        Ns = numel(txSym);
        nBlocks = ceil(Ns / Nc_symbols);
        
        h_per_symbol = zeros(Ns, 1);
        for b = 1:nBlocks
            scatter = sqrt(1/(Kf+1)) * (randn + 1j*randn) / sqrt(2);
            h_sample = sqrt(Kf/(Kf+1)) + scatter;
            h_sample = h_sample / abs(h_sample);
            
            idx_start = (b-1)*Nc_symbols + 1;
            idx_end = min(b*Nc_symbols, Ns);
            h_per_symbol(idx_start:idx_end) = h_sample;
        end
        
        noise = sigma_noise * (randn(size(txSym)) + 1j*randn(size(txSym)));
        rxSym = h_per_symbol .* txSym + noise;
        
        % LLR computation
        S = pskmod((0:M_mod-1).', M_mod, pi/4, 'gray');
        bitLabels = de2bi(0:M_mod-1, bitsPerSymbol, 'left-msb');
        
        llr_sym = zeros(Ns * bitsPerSymbol, 1);
        sigma2 = noiseVar_sym;
        
        for sIdx = 1:Ns
            r_sym = rxSym(sIdx);
            h_sym = h_per_symbol(sIdx);
            
            ll_point = -abs(r_sym - h_sym * S).^2 / sigma2;
            
            for bit_i = 1:bitsPerSymbol
                mask0 = (bitLabels(:, bit_i) == 0);
                mask1 = ~mask0;
                
                a = ll_point(mask0);
                b = ll_point(mask1);
                
                maxa = max(a);
                maxb = max(b);
                sumA = maxa + log(sum(exp(a - maxa)));
                sumB = maxb + log(sum(exp(b - maxb)));
                
                llr_sym((sIdx-1)*bitsPerSymbol + bit_i) = sumA - sumB;
            end
        end
        
        % Decode
        maxNumIter = 50;
        [u_hat, iter_used] = qc_ldpc_decode_improved(llr_sym, H, K_target, maxNumIter);
        
        % Count errors
        bErr = sum(u ~= u_hat);
        bitErrs = bitErrs + bErr;
        totalBits = totalBits + K_target;
        
        if bErr > 0
            blockErrs = blockErrs + 1;
        end
        
        totalIters = totalIters + iter_used;
        
        if mod(frames, 50) == 0
            fprintf('Frame %4d/%d: BER=%.3e, BLER=%.3e, AvgIter=%.1f\n', ...
                frames, current_maxFrames, bitErrs/totalBits, blockErrs/frames, ...
                totalIters/frames);
        end
    end
    
    %% -------- STORE RESULTS (Handle zero errors gracefully) --------
    if bitErrs == 0
        % Add small value instead of exact zero for plotting
        BER_ldpc(idx) = 1 / (totalBits);
    else
        BER_ldpc(idx) = bitErrs / totalBits;
    end
    
    if blockErrs == 0
        BLER_ldpc(idx) = 1 / frames;
    else
        BLER_ldpc(idx) = blockErrs / frames;
    end
    
    Iavg_ldpc(idx) = totalIters / frames;
    
    fprintf('>>> Eb/N0=%.1f dB: BER=%.4e, BLER=%.4e, AvgIter=%.2f\n\n', ...
        EbN0, BER_ldpc(idx), BLER_ldpc(idx), Iavg_ldpc(idx));
end

%% -------- PLOTTING --------
figure('Position', [100 100 1200 700]);

semilogy(EbN0_dB, BER_ldpc, '-o', 'LineWidth', 2.5, 'MarkerSize', 10, ...
    'Color', [0 0 0], 'DisplayName', 'BER');
hold on;
semilogy(EbN0_dB, BLER_ldpc, '-s', 'LineWidth', 2.5, 'MarkerSize', 10, ...
    'Color', [1 0 0], 'DisplayName', 'BLER');

grid on;
xlabel('Eb/N0 (dB)', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('Error Rate', 'FontSize', 12, 'FontWeight', 'bold');
legend('FontSize', 11, 'Location', 'northeast');
title(sprintf('QC-LDPC (%d,%d) QPSK + Block Rician (Nc=%d, K=%d)', ...
    N, K_target, Nc_symbols, Kf), 'FontSize', 13, 'FontWeight', 'bold');
ylim([1e-7 1]);
xlim([min(EbN0_dB)-0.5 max(EbN0_dB)+0.5]);
set(gca, 'FontSize', 11);

hold off;

fprintf('=== SIMULATION COMPLETE ===\n');

%% ================= FUNCTIONS =================

function H_base = create_qc_base_matrix_improved(I, J)
    % Create QC base matrix with better structure
    % Higher column weight for better decoding
    
    H_base = -1 * ones(J, I);
    
    % Each row has exactly 5 ones (row weight = 5)
    for j = 1:J
        cols = [];
        % Spread 5 ones across the row
        for k = 1:5
            col = mod(j + (k-1)*ceil(I/5) - 1, I) + 1;
            % Avoid duplicates
            while ismember(col, cols)
                col = mod(col, I) + 1;
            end
            cols = [cols, col];
        end
        
        for col = cols
            H_base(j, col) = 0;
        end
    end
    
    % Ensure no empty columns and rebalance
    for col = 1:I
        col_weight = sum(H_base(:, col) >= 0);
        
        if col_weight == 0
            % Add to this column
            row = mod(col-1, J) + 1;
            H_base(row, col) = 0;
        elseif col_weight > 8
            % Remove excess
            rows_with_one = find(H_base(:, col) >= 0);
            remove_count = col_weight - 8;
            for k = 1:remove_count
                H_base(rows_with_one(k), col) = -1;
            end
        end
    end
end

function H_full = expand_qc_matrix(H_base, r)
    % Expand QC base matrix
    [J, I] = size(H_base);
    M = J * r;
    N = I * r;
    
    H_full = zeros(M, N);
    
    for j = 1:J
        for i = 1:I
            if H_base(j, i) >= 0
                row_start = (j-1)*r + 1;
                row_end = j*r;
                col_start = (i-1)*r + 1;
                col_end = i*r;
                
                shift = mod(H_base(j, i), r);
                shifted_block = circshift(eye(r), shift, 2);
                H_full(row_start:row_end, col_start:col_end) = shifted_block;
            end
        end
    end
end

function verify_ldpc_matrix(H)
    M = size(H, 1);
    N = size(H, 2);
    
    avg_row_weight = mean(sum(H, 2));
    avg_col_weight = mean(sum(H, 1));
    
    fprintf('\nMatrix Verification:\n');
    fprintf('  Size: %d x %d\n', M, N);
    fprintf('  Avg row weight: %.2f\n', avg_row_weight);
    fprintf('  Avg col weight: %.2f\n', avg_col_weight);
    fprintf('  Sparsity: %.4f%%\n\n', 100*nnz(H)/(M*N));
end

function cw = qc_ldpc_encode(u, H, K)
    N = K + size(H, 1);
    cw = zeros(N, 1);
    cw(1:K) = u;
    
    H_bin = mod(H, 2);
    M = size(H, 1);
    
    for i = 1:M
        parity = mod(sum(cw(H_bin(i,:) == 1)), 2);
        
        parity_pos = find(H_bin(i, K+1:end));
        if ~isempty(parity_pos)
            idx = K + parity_pos(1);
            if idx <= N
                cw(idx) = parity;
            end
        end
    end
end

function [u_hat, iter_used] = qc_ldpc_decode_improved(LLR, H, K, max_iter)
    % Improved decoder that actually iterates
    [M, N] = size(H);
    H_bin = mod(H, 2);
    
    % Initialize with channel LLRs
    LLR = LLR(:);
    
    % Message passing variables
    msg_c2v = zeros(M, N);
    
    iter_used = max_iter;
    
    for iter = 1:max_iter
        % -------- V2C messages --------
        v2c = zeros(M, N);
        for n = 1:N
            check_list = find(H_bin(:, n));
            for m = check_list'
                others = check_list(check_list ~= m);
                
                v2c_val = LLR(n);
                if ~isempty(others)
                    v2c_val = v2c_val + sum(msg_c2v(others, n));
                end
                v2c(m, n) = v2c_val;
            end
        end
        
        % -------- C2V messages (min-sum) --------
        for m = 1:M
            var_list = find(H_bin(m, :));
            
            for n = var_list
                others = var_list(var_list ~= n);
                
                if isempty(others)
                    msg_c2v(m, n) = 0;
                else
                    msgs = v2c(m, others);
                    sign_prod = prod(sign(msgs + 1e-10));
                    min_mag = min(abs(msgs));
                    msg_c2v(m, n) = sign_prod * min_mag;
                end
            end
        end
        
        % -------- Compute posterior and hard decision --------
        llr_post = LLR;
        for n = 1:N
            check_list = find(H_bin(:, n));
            llr_post(n) = LLR(n) + sum(msg_c2v(check_list, n));
        end
        
        u_hat = (llr_post < 0);
        
        % -------- Check syndrome --------
        syndrome = mod(H_bin * u_hat, 2);
        if all(syndrome == 0)
            iter_used = iter;
            u_hat = u_hat(1:K);
            return;
        end
    end
    
    u_hat = u_hat(1:K);
end