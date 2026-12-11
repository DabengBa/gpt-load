import { Theme } from '@astryxdesign/core/theme'
import { createRoot } from 'react-dom/client'
import { InlineNotice } from '../../src/frontends/astryx/components/InlineNotice'
import { gptloadTheme } from '../../src/frontends/astryx/theme/gptload'
import '../../src/frontends/astryx/entry.css'

createRoot(document.getElementById('root')!).render(
  <Theme theme={gptloadTheme} mode="light">
    <div id="status">
      <InlineNotice tone="success" glyph="★" action={<button>Retry</button>}>
        Saved
      </InlineNotice>
    </div>
    <div id="alert">
      <InlineNotice tone="danger" action={<button>Fix</button>}>
        Failed
      </InlineNotice>
    </div>
    <div id="hint">
      <InlineNotice appearance="hint">Hint</InlineNotice>
    </div>
    <div id="ledger">
      <InlineNotice appearance="ledger" tone="warning">
        Ledger
      </InlineNotice>
    </div>
    <div id="ledger-hint">
      <InlineNotice appearance="ledger-hint">Ledger hint</InlineNotice>
    </div>
    <div id="auth">
      <InlineNotice appearance="auth" tone="danger">
        Auth
      </InlineNotice>
    </div>
  </Theme>,
)
