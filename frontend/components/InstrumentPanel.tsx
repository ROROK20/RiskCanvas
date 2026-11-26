import type { CSSProperties } from "react";
import type { RiskMetrics } from "@/lib/mockRisk";
import { fmtPct, fmtRatio, fmtUsd } from "@/lib/format";

/**
 * A readout's label: the plain name a visitor reads first, then the precise term a
 * risk analyst checks it against. The space between them is real text, so the page's
 * text (and docs/capture.json, which records it) reads "Bad-day loss VaR 95%, 1 day".
 */
function Label({ name, term }: { name: string; term: string }) {
  return (
    <dt className="readout-label">
      <span className="readout-name">{name}</span> <span className="readout-term">{term}</span>
    </dt>
  );
}

function ScaleReadout({
  name,
  term,
  value,
  usd,
  level,
  primary,
}: {
  name: string;
  term: string;
  value: string;
  usd?: string;
  level: number;
  primary?: boolean;
}) {
  return (
    <div className="scale-readout" style={{ "--level": level } as CSSProperties}>
      <Label name={name} term={term} />
      {/* The figures step down on the narrowest phones, where a six-character reading
          ("11.98%") outgrows its column at full size. */}
      <dd
        className={
          primary
            ? "figure text-[2.125rem] font-bold leading-[3.25rem] min-[360px]:text-[2.5rem]"
            : "figure text-[1.75rem] leading-[3.25rem] min-[360px]:text-[2rem]"
        }
      >
        {value}
      </dd>
      {usd && <dd className="figure text-base">{usd}</dd>}
    </div>
  );
}

function DataLine({ name, term, value }: { name: string; term: string; value: string }) {
  return (
    <div className="dataline">
      <Label name={name} term={term} />
      <dd className="figure text-base">{value}</dd>
    </div>
  );
}

/**
 * The risk readouts, in soft white whatever their value: an ordinary VaR is not an
 * alarm, and a good Sharpe does not need a colour either. The order of this list and
 * its labels are what docs/capture.json records and tests/test_capture.py checks.
 */
export function InstrumentPanel({ metrics: m, initialValue }: { metrics: RiskMetrics; initialValue: number }) {
  const usd = (n: number) => fmtUsd(n * initialValue);
  const scale = Math.max(m.var95_1d, m.var99_1d, m.cvar95, m.var95_10d);
  const level = (n: number) => (scale > 0 ? Math.min(Math.max(n, 0) / scale, 1) : 0);
  return (
    <section aria-label="Risk readouts" className="mt-5 border-t border-rule pt-4">
      <dl className="panel" data-testid="risk-readouts">
        <ScaleReadout primary name="Bad-day loss" term="VaR 95%, 1 day" value={fmtPct(m.var95_1d)} usd={usd(m.var95_1d)} level={level(m.var95_1d)} />
        <ScaleReadout name="Severe-day loss" term="VaR 99%, 1 day" value={fmtPct(m.var99_1d)} usd={usd(m.var99_1d)} level={level(m.var99_1d)} />
        <ScaleReadout name="Bad-day average" term="CVaR 95%, 1 day" value={fmtPct(m.cvar95)} usd={usd(m.cvar95)} level={level(m.cvar95)} />
        <DataLine name="Deepest fall" term="Max drawdown" value={fmtPct(m.maxDrawdown)} />
        <DataLine name="Reward per risk" term="Sharpe ratio" value={fmtRatio(m.sharpe)} />
        <DataLine name="Reward per downside" term="Sortino ratio" value={fmtRatio(m.sortino)} />
        <DataLine name="Yearly growth" term="CAGR" value={fmtPct(m.cagr)} />
        <DataLine name="Yearly swings" term="Annual volatility" value={fmtPct(m.annualVol)} />
        <DataLine name="Growth per fall" term="Calmar ratio" value={fmtRatio(m.calmar)} />
        <DataLine name="Lopsidedness" term="Skewness" value={fmtRatio(m.skewness)} />
        <DataLine name="Tail heaviness" term="Excess kurtosis" value={fmtRatio(m.excessKurtosis)} />
        <ScaleReadout name="Bad two-week loss" term="VaR 95%, 10 days" value={fmtPct(m.var95_10d)} level={level(m.var95_10d)} />
      </dl>
      <p className="mt-2 max-w-[90ch] text-xs leading-5 text-label">
        A bad day is one of the worst 1 in 20 trading days, a severe day one of the worst 1 in 100. Each loses at least
        its loss figure; the bad-day average is the mean loss over the bad days. The four scales run from zero to the
        largest of the four readings.
      </p>
    </section>
  );
}
