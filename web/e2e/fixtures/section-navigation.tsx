import { useState } from 'react'
import { createRoot } from 'react-dom/client'
import { SectionNav } from '../../src/frontends/astryx/components/SectionNav'

function Fixture() {
  const [value, setValue] = useState('one')
  return (
    <>
      <SectionNav
        label="Sections"
        value={value}
        onSelect={setValue}
        items={[
          { id: 'one', label: 'One' },
          { id: 'two', label: 'Two' },
          { id: 'disabled', label: 'Disabled', disabled: true },
        ]}
      />
      <h2 id="one" tabIndex={-1}>
        One heading
      </h2>
      <h2 id="two" tabIndex={-1}>
        Two heading
      </h2>
    </>
  )
}
createRoot(document.getElementById('root')!).render(<Fixture />)
