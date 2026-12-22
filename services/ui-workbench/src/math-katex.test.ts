import katex from "katex";
import { describe, expect, it } from "vitest";
import { renderInlineProse } from "./drawer";

const ARCHETYPE_BLOCKS: Record<string, string[]> = {
  "strat-cluster-momentum": [
    String.raw`\mathcal{F}_t = \left\{ X_{i,\tau} : \tau \le t \;\land\; \mathrm{knowledge\_time}(X_{i,\tau}) \le t \right\}`,
    String.raw`\mathrm{GK}_{i,t} = \tfrac{1}{2}\left(\ln\frac{H_{i,t}}{L_{i,t}}\right)^2 - (2\ln 2 - 1)\left(\ln\frac{C_{i,t}}{O_{i,t}}\right)^2`,
    String.raw`\max_{w} \frac{w^\top \hat{\mu} - r_f}{\sqrt{w^\top \hat{\Sigma} w}} \quad \text{s.t.} \quad \mathbf{1}^\top w = 1,\; \frac{1}{2N} \le w_i \le w_{\max} = 0.10`,
    String.raw`\mathrm{ARI} = \frac{\sum_{ij}\binom{n_{ij}}{2} - \mathbb{E}[\mathrm{RI}]}{\tfrac{1}{2}(\sum_i\binom{a_i}{2}+\sum_j\binom{b_j}{2}) - \mathbb{E}[\mathrm{RI}]}`,
  ],
  "strat-sentiment": [
    String.raw`\mathrm{knowledge\_time}(V_{i,d}) = d + 36\mathrm{h} \quad (\text{decision day views excluded})`,
    String.raw`z_{i,t} = \frac{L_{i,t} - \mu_{i,t}}{\sigma_{i,t}}, \quad \sigma_{i,t} = \mathrm{std}_{b}(\bar{v}_{i,b},\;\mathrm{ddof}=1)`,
    String.raw`w^{\mathrm{LS}}_{i,t} = \begin{cases} +1/q & i \in Q_5 \\ -1/q & i \in Q_1 \\ 0 & \text{otherwise} \end{cases}, \quad q = \max(1, \lfloor M / 5 \rfloor)`,
    String.raw`\mathrm{SE}_{\mathrm{Lo}}(\widehat{\mathrm{SR}}_m) = \sqrt{\frac{1 - \hat{\gamma}_3 \widehat{\mathrm{SR}}_m + \frac{\hat{\gamma}_4 - 1}{4}\widehat{\mathrm{SR}}_m^2}{n - 1}}`,
  ],
  "strat-garch-breakout": [
    String.raw`\omega = \frac{\hat{\omega}_{\%}}{10^4}, \quad h_{i,t} = \omega + \alpha\,r_{i,t-1}^2 + \beta\,h_{i,t-1}, \quad \hat{\sigma}_{i,t} = \sqrt{h_{i,t}}`,
    String.raw`p_{i,t} = \begin{cases} \mathrm{sign}(z_{i,t}) & |z_{i,t}| > \theta \text{ (reset hold timer } H\text{)} \\ p_{i,t-1} & \text{remaining} > 0 \\ 0 & \text{otherwise} \end{cases}`,
    String.raw`\mathrm{QLIKE}_t = \ln h_t + \frac{r_t^2}{h_t}, \quad d_t = \mathrm{QLIKE}^{\mathrm{GARCH}}_t - \mathrm{QLIKE}^{\mathrm{EWMA}}_t`,
    String.raw`\mathrm{DM} = \frac{\bar{d}}{\widehat{\mathrm{SE}}_{\mathrm{NW}}(\bar{d})}, \quad L = \lfloor 4(T/100)^{2/9} \rfloor`,
  ],
  "strat-garch-intraday": [
    String.raw`\mathcal{F}_t = \left\{ P_{i,\tau}^{\mathrm{first}} : \tau \le t \;\land\; \mathrm{knowledge\_time} \le t \right\}, \quad d(t) = \lfloor t - 1\,\mu\mathrm{s}\rfloor_{\mathrm{1D}}`,
    String.raw`r^{\mathrm{daily}}_{i,d} = \ln\frac{C_{i,d}^{\mathrm{first}}}{C_{i,d-1}^{\mathrm{first}}}, \quad RV_{i,d} = \sum_{t \in \mathcal{B}_d} r_{i,t}^2, \quad |\mathcal{B}_d| = 288`,
    String.raw`\pi_{i,d} = \frac{\hat{h}_{i,d+1\mid d} - s^2_{i,d}}{s^2_{i,d}}, \quad z^{\mathrm{prem}}_{i,d} = \frac{\pi_{i,d} - \bar{\pi}_{i,d}}{\mathrm{sd}_{W_{\pi}}(\pi_{i,d})} \quad (\mathrm{ddof}=1,\; W_{\pi}=90)`,
    String.raw`w^{\mathrm{raw}}_{i,t} = \frac{p_{i,t}}{N_{\mathrm{sym}}} \min\!\left(\frac{\sigma_{\mathrm{target}}}{\hat{\sigma}_{i,d(t)}\sqrt{365}},\, L_{\max}\right), \quad w_{i,t} = \mathrm{flatten\_at}(w^{\mathrm{raw}}_{i,t},\; \text{end}_{23{:}55} \lor \text{end}_{00{:}00})`,
    String.raw`\mathrm{QLIKE}_{i,d} = \ln\hat{h}_{i,d} + \frac{RV_{i,d}}{\hat{h}_{i,d}}, \quad \mathrm{DM}_b = \frac{\bar{d}_b}{\widehat{\mathrm{SE}}_{\mathrm{NW}}(\bar{d}_b)}`,
  ],
  "strat-trend-carry": [
    String.raw`\hat{\sigma}_{i,t} = \mathrm{EWMA}_{30}(r_{i,t})\sqrt{365}, \quad s^{\mathrm{trend}}_{i,t} = \tanh\!\left(\frac{\mathrm{trend}_{i,t}}{(\hat{\sigma}_{i,t}/\sqrt{365})\sqrt{L_{\mathrm{slow}}}}\right)`,
    String.raw`\mathrm{raw}_{i,t} = (1 - \lambda_c)\,s^{\mathrm{trend}}_{i,t} - \lambda_c\,z^{\mathrm{carry}}_{i,t}, \quad \lambda_c = 0.35`,
    String.raw`w_{i,t} = \begin{cases} \tilde{w}_{i,t} & |\tilde{w}_{i,t} - w_{i,t-1}| > \frac{b}{N_{\mathrm{sym}}} \\ w_{i,t-1} & \text{otherwise} \end{cases}, \quad b = 0.10`,
    String.raw`r^{\mathrm{gross}}_t = \sum_i w^{\mathrm{held}}_{i,t}\left(r_{i,t} + \mathrm{carry}_{i,t}\right), \quad \mathrm{carry}_{i,t} = -f_{i,t}`,
  ],
  allocator: [
    String.raw`\widehat{\Sigma}_t = (1 - \delta_t)\,S_t + \delta_t\,\mu_t I_K, \quad S_t = \frac{1}{L} X_t^\top X_t`,
    String.raw`\min_{x > 0}\;\frac{1}{2} x^\top \widehat{\Sigma}_t x - \sum_{k \in \mathcal{A}_t} \frac{1}{|\mathcal{A}_t|} \ln x_k, \quad w = \frac{x}{\mathbf{1}^\top x}`,
    String.raw`\mathrm{RC}_k = \frac{w_k (\widehat{\Sigma}_t w)_k}{w^\top \widehat{\Sigma}_t w}, \quad d_{ij} = \sqrt{\frac{1}{2}(1 - \rho_{ij})}, \quad \alpha = 1 - \frac{v_L}{v_L + v_R}`,
    String.raw`\tau_t = \sum_k W^{\mathrm{held}}_{k,t}\,\tau_{k,t} + \sum_k \left|W^{\mathrm{held}}_{k,t} - W^{\mathrm{held}}_{k,t-1}\right|, \quad \mathrm{impact\_unit}_t = \sum_k \left|W^{\mathrm{held}}_{k,t}\right|^{3/2} u_{k,t}`,
  ],
  "portfolio-optimizer": [
    String.raw`P^{\mathrm{EUR}}_{i,t} = \begin{cases} P_{i,t} & \text{if } c_i = \mathrm{EUR}, \\ P_{i,t} / \mathrm{FX}_{c_i/\mathrm{EUR},t}^{\mathrm{first}} & \text{otherwise} \end{cases}`,
    String.raw`\Pi = \lambda\,\hat{\Sigma}\,w_{\mathrm{mkt}}, \quad \mu_{\mathrm{BL}} = \left[(\tau\hat{\Sigma})^{-1} + P^\top \Omega^{-1} P\right]^{-1} \left[(\tau\hat{\Sigma})^{-1}\Pi + P^\top \Omega^{-1} Q\right]`,
    String.raw`w^{\mathrm{MV}} = \arg\max_w \;\tilde{\mu}^\top w - \frac{\lambda}{2}\,w^\top \hat{\Sigma} w, \quad w^{\mathrm{MinV}} = \arg\min_w \;w^\top \hat{\Sigma} w`,
    String.raw`\Delta_i = 0 \;\; (\text{non\_tradable}), \quad \Delta_i \ge 0 \;\; (\text{core\_hold}), \quad |\Delta_i| \in \{0\} \cup [\Delta_{\min}, \infty)`,
    String.raw`\mathrm{Overlap}(A,B) = \sum_k \min(w_{A,k}, w_{B,k}), \quad G^{\mathrm{real}}_i = \max(-\Delta_i, 0)\cdot\frac{r_i}{1+r_i}`,
  ],
  "strat-dsp-kalman": [
    String.raw`x_{i,t} = \begin{bmatrix}\ell_{i,t} \\ v_{i,t}\end{bmatrix} = F x_{i,t-1} + \eta_{i,t},\quad F = \begin{bmatrix}1 & 1 \\ 0 & 1\end{bmatrix},\quad Q = q\begin{bmatrix}\tfrac{1}{3} & \tfrac{1}{2} \\ \tfrac{1}{2} & 1\end{bmatrix}`,
    String.raw`P_{t\mid t} = (I - K_t H) P_{t\mid t-1} (I - K_t H)^\top + K_t R K_t^\top, \quad s^{\mathrm{kal}}_{i,t} = \tanh\!\left(\frac{\hat{v}_{i,t\mid t}}{2\sqrt{P^{(1,1)}_{i,t\mid t}}}\right)`,
    String.raw`D_{ij} = \sqrt{2(1 - C_{ij})},\quad A_{ij} = e^{-D_{ij}}\,\mathbf{1}_{(i,j)\in\mathrm{MST}}, \quad L_{\mathrm{rw}} = I - \Delta^{-1}A,\quad \tilde{s}_t = (I - \gamma_L L_{\mathrm{rw},t})\,s^{\mathrm{kal}}_t`,
    String.raw`\lambda_+ = \left(1 + \sqrt{\frac{N}{T}}\right)^2,\quad H_{\mathrm{spec},t} = -\frac{1}{\ln K}\sum_{k=1}^{K} p_{k,t}\ln p_{k,t}`,
    String.raw`S^+_t = \max(0, S^+_{t-1} + z_t - k),\quad S^-_t = \max(0, S^-_{t-1} - z_t - k),\quad z_t = \mathrm{clip}\!\left(\frac{r_{m,t} - \hat{\mu}_{t-1}}{\max(\hat{\sigma}_{t-1}, 10^{-8})},\; -8,\; 8\right)\; (\mathrm{ddof}=1)`,
    String.raw`w_{i,t} = \begin{cases} w^{\mathrm{target}}_{i,t} & |w^{\mathrm{target}}_{i,t} - w_{i,t-1}| > \delta_{\mathrm{db}} \;\lor\; (w^{\mathrm{target}}_{i,t} = 0 \land w_{i,t-1} > 0) \\ w_{i,t-1} & \text{otherwise} \end{cases}, \quad \delta_{\mathrm{db}} = 0.015`,
  ],
  "strat-macro-etf-rotator": [
    String.raw`P^{\mathrm{EUR}}_{i,t} = \begin{cases} P^{\mathrm{first}}_{i,t} & c_i = \mathrm{EUR} \\ P^{\mathrm{first}}_{i,t} / \mathrm{FX}^{\mathrm{first}}_{c_i/\mathrm{EUR},t} & c_i \neq \mathrm{EUR} \end{cases}`,
    String.raw`r^{\mathrm{netTER}}_{i,t} = \frac{P^{\mathrm{EUR},\mathrm{latest}}_{i,t}}{P^{\mathrm{EUR},\mathrm{latest}}_{i,t-1}} - 1 - \frac{\mathrm{TER}_i}{252}`,
    String.raw`\widehat{\mathrm{SR}}_{i,t}(L) = \frac{\bar{r}_{i,t-L:t} - \bar{r}^{\mathrm{ESTR}}_{t-L:t}}{\mathrm{sd}_{t-L:t}(r_i)\;(\mathrm{ddof}=1)}\sqrt{252}`,
    String.raw`\mathrm{stressed}_t = \mathbf{1}\!\left[\mathrm{median}_i\!\left(\frac{\hat{\sigma}_{i,20,t}}{\hat{\sigma}_{i,126,t}}\right) > 1.25 \;\lor\; \Delta_{63} r^{\mathrm{ESTR},\mathrm{ann}}_t > 0.005\right]`,
    String.raw`w^{\star}_{i,t} = \mathrm{clip}\!\left(\frac{1/\hat{\sigma}_{i,126,t}}{\sum_{j \in \mathcal{P}_t} 1/\hat{\sigma}_{j,126,t}},\; 0,\; 0.25\right) \quad (\text{calm; residual } 1 - \sum w \to \mathcal{D}_t)`,
    String.raw`w^{\star}_{i,t} = 0.25\;\mathbf{1}_{i \in \mathcal{D}_t} + 0.25\;\mathbf{1}_{i \notin \mathcal{D}_t \land \widehat{\mathrm{SR}}_{i,t} > 0.2} \quad (\text{stressed, } \sum_i w^{\star}_{i,t} \le 1)`,
    String.raw`w_{i,t} = \begin{cases} w^{\star}_{i,t} & |w^{\star}_{i,t} - w_{i,t-1}| \ge \delta_{\mathrm{db}} \;\lor\; \neg\mathrm{valid}_{i,t} \\ w_{i,t-1} & \text{otherwise} \end{cases}, \quad \delta_{\mathrm{db}} \in \{0.04, 0.08\}`,
  ],
  "strat-residual-momentum": [
    String.raw`\mathcal{F}_t = \left\{ X_{i,\tau} : \tau \le t \;\land\; \mathrm{knowledge\_time}(X_{i,\tau}) \le t \right\},\quad i \in \mathrm{PIT\_SP500}(t)`,
    String.raw`\hat{\beta}_{i,t} = \frac{\sum_{\tau \in \mathcal{T}_t}(x_\tau - \bar{x})(y_{i,\tau} - \bar{y}_i)}{\sum_{\tau \in \mathcal{T}_t}(x_\tau - \bar{x})^2}, \qquad \tilde{\varepsilon}_{i,\tau} = y_{i,\tau} - \hat{\beta}_{i,t}\,x_\tau`,
    String.raw`s_{i,t} = \frac{\bar{\tilde{\varepsilon}}_{i,t}}{\mathrm{sd}_{\tau \in \mathcal{T}_t}(\tilde{\varepsilon}_{i,\tau})\;(\mathrm{ddof}=1)}\sqrt{n_{i,t}} - \lambda_{\beta} \max\!\left(0,\; \hat{\beta}_{i,t} - 1\right)`,
    String.raw`w^{\mathrm{raw}}_{i,t} = \min\!\left(\frac{1/\hat{\sigma}^{-}_{i,63,t}}{\sum_{j \in \mathcal{K}_t} 1/\hat{\sigma}^{-}_{j,63,t}},\; 0.10\right),\quad \mathrm{scale}_t = \min\!\left(1,\; \frac{0.12}{\hat{\sigma}_{p,63,t}\sqrt{252}}\right)`,
  ],
  "strat-dsp-supersmoother": [
    String.raw`a_1(P) = \exp\!\left(-\frac{\sqrt{2}\pi}{P}\right), \quad c_2 = 2a_1\cos\!\left(\frac{\sqrt{2}\pi}{P}\right), \quad c_3 = -a_1^2, \quad c_1 = 1 - c_2 - c_3`,
    String.raw`y_t = \frac{c_1}{2}(x_t + x_{t-1}) + c_2 y_{t-1} + c_3 y_{t-2}, \quad s^{\mathrm{SS}}_{i,t} = \tanh\!\left(\frac{\mathrm{SS}_{16}(x_{i,t}) - \mathrm{SS}_{64}(x_{i,t})}{\hat{\sigma}^{\mathrm{daily}}_{i,t}\sqrt{L_{\mathrm{slow}}}}\right)`,
    String.raw`\mathrm{raw}_{i,t} = (1 - \lambda_c)\,s^{\mathrm{SS}}_{i,t} - \lambda_c\,z^{\mathrm{carry}}_{i,t}, \quad \lambda_c = 0.25, \quad \tilde{w}_{i,t} = \mathrm{clip}\!\left(\frac{\mathrm{raw}_{i,t}}{N_{\mathrm{sym}}}\cdot\frac{\sigma^*}{\hat{\sigma}^{\mathrm{ann}}_{i,t}},\,-0.25,\,0.25\right)`,
    String.raw`w_{i,t} = \begin{cases} \tilde{w}_{i,t} & |\tilde{w}_{i,t} - w_{i,t-1}| > b \;\lor\; |\tilde{w}_{i,t}| \le 10^{-12} \\ w_{i,t-1} & \text{otherwise} \end{cases}, \quad b = 0.04`,
  ],
};

const SHARED_COST_BLOCKS = [
  String.raw`r^{\mathrm{net}}_t = s \left(r^{\mathrm{gross}}_t - \frac{c}{10^4}\,\tau_t\right) - s^{3/2}\sqrt{A}\cdot\mathrm{impact\_unit}_t`,
  String.raw`\mathrm{impact\_unit}_t = \sum_{i} Y\,\hat{\sigma}_{i,t-1}\,\frac{|\Delta w_{i,t}|^{3/2}}{\sqrt{\mathrm{ADV}_{i,t-1}}}`,
];

describe("KaTeX rendering for all strategy, allocator & optimizer archetypes", () => {
  for (const [moduleId, blocks] of Object.entries(ARCHETYPE_BLOCKS)) {
    it(`renders ${moduleId} equations strictly without errors`, () => {
      for (const latex of blocks) {
        const html = katex.renderToString(latex, {
          throwOnError: true,
          displayMode: true,
        });
        expect(html).toContain("katex");
        expect(html).not.toContain("katex-error");
      }
    });
  }

  it("renders shared execution cost & square-root impact equations strictly", () => {
    for (const latex of SHARED_COST_BLOCKS) {
      const html = katex.renderToString(latex, {
        throwOnError: true,
        displayMode: true,
      });
      expect(html).toContain("katex");
      expect(html).not.toContain("katex-error");
    }
  });

  it("renders inline prose `code` and *emphasis* safely without raw HTML", () => {
    const out = renderInlineProse("Use `flatten_at` on *UTC* day ends.");
    expect(out.length).toBe(5);
    expect(out[0]).toBe("Use ");
    expect((out[1] as { type: string; props: { children: string } }).type).toBe("code");
    expect((out[1] as { type: string; props: { children: string } }).props.children).toBe("flatten_at");
    expect((out[3] as { type: string; props: { children: string } }).type).toBe("em");
    expect((out[3] as { type: string; props: { children: string } }).props.children).toBe("UTC");
  });
});
