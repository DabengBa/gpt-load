import { Button, Table } from '@astryxdesign/core'
import { Theme } from '@astryxdesign/core/theme'
import { useState } from 'react'
import { createRoot } from 'react-dom/client'
import { DetailPanel } from '../../src/frontends/astryx/components/DetailPanel'
import { defaultThemeSlug, themes } from '../../src/astryx-themes'
import '../../src/frontends/astryx/entry.css'

function Fixture() {
  const [open, setOpen] = useState(false)
  return (
    <Theme theme={themes[defaultThemeSlug]} mode="light">
      <Table
        aria-label="Unscoped table"
        data={[{ name: 'Row' }]}
        columns={[{ key: 'name', header: 'Name' }]}
      />
      <Button label="Open drawer" onClick={() => setOpen(true)} />
      <DetailPanel
        isOpen={open}
        onOpenChange={setOpen}
        title={'very-long-model-identifier-'.repeat(12)}
        subtitle="Drawer subtitle"
        width="wide"
        footer={<Button label="Last action" />}
      >
        <Button label="Body action" />
      </DetailPanel>
    </Theme>
  )
}

createRoot(document.getElementById('root')!).render(<Fixture />)
