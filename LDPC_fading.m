%% -------- Simulation parameters
N   = 1296;           % codeword length (coded bits)
K_target = 648;       % information bits (choose to match product-code rate ~0.66)
R = K_target / N;     % code rate ~0.660
EbN0_dB = 0:1:8;   % Eb/N0 points to evaluate (dB)
numEb = numel(EbN0_dB);

maxFrames = 5000;      % frames per Eb point (increase for accuracy)
maxBitErrors = 1e4;   % early stop when many bit errors collected
maxBlockErrors = 1e3; % early stop on block errors (optional)
minBlockErrors = 100;
M = 4;                % QPSK
bitsPerSymbol = log2(M);

%% -------- Create LDPC parity-check matrix and configs --------
% Create a parity-check matrix for desired (N,K)
H = ldpcPCM(N, K_target);                  % R2025a+ function.
encCfg = ldpcEncoderConfig(H);             % encoder config object.
decCfg = ldpcDecoderConfig(H);             % decoder config object.

% Display basic info
fprintf('LDPC: N=%d, K=%d, rate=%.4f\n', N, K_target, R);

%% -------- allocate result arrays --------
BER_ldpc  = zeros(1,numEb);
BLER_ldpc = zeros(1,numEb);
Iavg_ldpc = zeros(1,numEb);   % average iterations returned by decoder
NG_ldpc   = NaN(1,numEb);     % not applicable for LDPC (placeholder)

%% -------- Block-Rician parameters (NEW) --------
Nc_symbols = 256;      % coherence block length in symbols (paper used Nc=256)
Kf = 8;                % Rician K-factor (linear)
% Rician generation: h = sqrt(Kf/(Kf+1))*LOS + sqrt(1/(Kf+1))*CN(0,1)
LOS_amp = 1;           % LOS amplitude (set to 1). Change to complex LOS if needed.

%% -------- main SNR loop --------
for idx = 1:numEb
    EbN0 = EbN0_dB(idx);
    % Convert Eb/N0 to Es/N0 for QPSK (EsN0 = EbN0 + 10*log10(R * bitsPerSymbol))
    EsN0_dB = EbN0 + 10*log10(R * bitsPerSymbol);
    EsN0 = 10^(EsN0_dB/10);
    noiseVar_sym = 1 / (2*EsN0); % assuming unit-symbol energy -> sigma^2 per complex dim

    bitErrs = 0;
    blockErrs = 0;
    totalBits = 0;
    totalIters = 0;
    frames = 0;

    while frames < maxFrames && bitErrs < maxBitErrors && blockErrs < maxBlockErrors
        frames = frames + 1;

        % ---- generate random info bits ----
        u = randi([0 1], K_target, 1);  % information bits (column)

        % ---- LDPC encode ----
        cw = ldpcEncode(u, encCfg);     % returns codeword length N (column).
        % cw is binary column vector length N

        % ---- QPSK modulation (Gray mapping) ----
        % Map bits -> symbols: take 2 bits per symbol, left-msb mapping
        bitsPerSym = bitsPerSymbol;
        % ensure cw length divisible by bitsPerSymbol
        symbolsBits = reshape(cw, bitsPerSym, []).';   % each row is one symbol's bits
        symInts = bi2de(symbolsBits, 'left-msb');       % integers 0..3

        txSym = pskmod(symInts, M, pi/4, 'gray');      % QPSK pi/4 rotate + Gray mapping

        %% ---- BLOCK RICIAN FADING + AWGN (REPLACED SECTION) ----
        % txSym: column vector of symbols (length Ns)
        Ns = numel(txSym);                       % number of symbols
        symbols_per_block = Nc_symbols;          % coherence block length in symbols
        nBlocks = ceil(Ns / symbols_per_block);

        % Generate one Rician gain per block
        % complex Gaussian CN(0,1) normalized by sqrt(2) per dimension
        sigma_scatter = sqrt(1/(Kf+1));  % scatter scale
        LOS_component = LOS_amp * (1);   % LOS amplitude (real 1). Change to complex phase if needed.
        h_blocks = zeros(nBlocks,1);
        for b = 1:nBlocks
            scatter = sigma_scatter * ( (randn + 1j*randn)/sqrt(2) );
            h_blocks(b) = sqrt(Kf/(Kf+1)) * LOS_component + scatter;
        end
        % expand h per symbol
        h_per_symbol = zeros(Ns,1);
        for b = 1:nBlocks
            idx_start = (b-1)*symbols_per_block + 1;
            idx_end = min(b*symbols_per_block, Ns);
            h_per_symbol(idx_start:idx_end) = h_blocks(b);
        end

        % apply fading, then AWGN
        noise = sqrt(noiseVar_sym) * (randn(size(txSym)) + 1j*randn(size(txSym)));
        rxSym = h_per_symbol .* txSym + noise;
        % ---- end block Rician fading + AWGN ----

        % ---- Soft LLR computation for QPSK (per symbol, 2 bits) ----
        % For QPSK with constellation S = pskmod(0:3,4,pi/4,'gray')
        S = pskmod((0:M-1).', M, pi/4, 'gray');   % column vector of constellation points
        % Precompute bit labels for M symbols: bits(k, b) = 0 or 1
        bitLabels = de2bi(0:M-1, bitsPerSymbol, 'left-msb'); % M x 2
        % For each received symbol compute per-bit LLR (use known h_per_symbol)
        Ns = numel(rxSym);
        llr_sym = zeros(Ns * bitsPerSymbol,1);  % final LLR vector length N
        sigma2 = noiseVar_sym;
        for sIdx = 1:Ns
            r = rxSym(sIdx);
            h = h_per_symbol(sIdx);   % corresponding channel gain (CSI assumed known)
            % compute log-likelihood for each constellation point: -|r - h*S|^2 / sigma2
            ll_point = -abs(r - h * S).^2 / sigma2;
            % convert to probabilities (log-sum-exp stable)
            for bit_i = 1:bitsPerSymbol
                mask0 = (bitLabels(:,bit_i) == 0);
                mask1 = ~mask0;
                a = ll_point(mask0);
                b = ll_point(mask1);
                maxa = max(a); maxb = max(b);
                sumA = maxa + log(sum(exp(a - maxa)));
                sumB = maxb + log(sum(exp(b - maxb)));
                L = sumA - sumB;
                llr_sym((sIdx-1)*bitsPerSymbol + bit_i) = L;
            end
        end
        % Note: LLR ordering here follows the same bit ordering used in modulation:
        % we created symbolsBits with 'left-msb'; ldpcDecode expects LLRs in coded-bit order
        LLR_coded = llr_sym;  % length N

        % ---- LDPC decode (soft-in) ----
        maxNumIter = 50; % you can tune
        [decodedBits, actNumIter, finalParityChecks] = ldpcDecode(LLR_coded, decCfg, maxNumIter);
        % decodedBits is length K_target (information part) by default

        % ---- error counting ----
        % ldpcDecode returns by default the information part (K bits). Confirm with docs.
        uHat = decodedBits(:);
        bErr = sum(u ~= uHat);
        bitErrs = bitErrs + bErr;
        totalBits = totalBits + K_target;
        if bErr > 0
            blockErrs = blockErrs + 1;
        end
        totalIters = totalIters + mean(actNumIter(:)); % actNumIter can be per codeword

    end % frames loop

    % ---- store results ----
    BER_ldpc(idx)  = bitErrs / totalBits;
    BLER_ldpc(idx) = blockErrs / frames;
    Iavg_ldpc(idx) = totalIters / frames;

    fprintf('Eb/N0=%.2f dB: Frames=%d, BER=%.3e, BLER=%.3e, Iavg=%.2f\n', ...
        EbN0, frames, BER_ldpc(idx), BLER_ldpc(idx), Iavg_ldpc(idx));
end
%% -------- Plot comparison against your SOGRAND results (example arrays) --------
% Replace these with your actual arrays if you want; example from your earlier data:
EbN0_user = EbN0_dB;
BER_H  = [0.11586 0.097441 0.080518 0.065178 0.036598];
BER_C  = [0.12768 0.11293 0.091408 0.06232 0.039216]; % your CRC^2
BER_B  = [0.13037 0.11265 0.090089 0.057145 0.044467]; % eBCH^2

figure; semilogy(EbN0_user, BER_H, '-ob','LineWidth',1.5); hold on
semilogy(EbN0_user, BER_C, '-sr','LineWidth',1.5)
semilogy(EbN0_user, BER_B, '-^g','LineWidth',1.5)
semilogy(EbN0_user, BER_ldpc, '--dk','LineWidth',2) % LDPC curve
grid on; xlabel('E_b/N_0 (dB)'); ylabel('BER'); title('BER Comparison (SOGRAND product vs LDPC(1024,676))')
legend('Hamming^2(31,26)','CRC^2(31,25)','eBCH^2(32,26)','LDPC(1024,676) BP','Location','southwest')