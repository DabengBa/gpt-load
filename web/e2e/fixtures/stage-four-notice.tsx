import { Button } from '@astryxdesign/core/Button'
import { VStack } from '@astryxdesign/core/VStack'
import { Theme } from '@astryxdesign/core/theme'
import { createRoot } from 'react-dom/client'
import { InlineNotice } from '../../src/frontends/astryx/components/InlineNotice'
import { gptloadTheme } from '../../src/frontends/astryx/theme/gptload'
import '../../src/frontends/astryx/entry.css'

createRoot(document.getElementById('root')!).render(
  <Theme theme={gptloadTheme} mode="light">
    <VStack id="status">
      <InlineNotice tone="success" glyph="★" action={<Button label="Retry" />}>
        Saved
      </InlineNotice>
    </VStack>
    <VStack id="alert">
      <InlineNotice tone="danger" action={<Button label="Fix" />}>
        Failed
      </InlineNotice>
    </VStack>
    <VStack id="hint">
      <InlineNotice appearance="hint">Hint</InlineNotice>
    </VStack>
    <VStack id="ledger">
      <InlineNotice appearance="ledger" tone="warning">
        Ledger
      </InlineNotice>
    </VStack>
    <VStack id="ledger-hint">
      <InlineNotice appearance="ledger-hint">Ledger hint</InlineNotice>
    </VStack>
    <VStack id="auth">
      <InlineNotice appearance="auth" tone="danger">
        Auth
      </InlineNotice>
    </VStack>
  </Theme>,
)
