import { Heading } from '@astryxdesign/core/Heading'
import {
  createRootRoute,
  createRouter,
  createMemoryHistory,
  RouterProvider,
} from '@tanstack/react-router'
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
        onNavigate={setValue}
        items={[
          { id: 'one', search: { section: 'one' }, label: 'One' },
          { id: 'two', search: { section: 'two' }, label: 'Two' },
          { id: 'disabled', search: { section: 'disabled' }, label: 'Disabled', disabled: true },
        ]}
      />
      <Heading level={2} id="one" tabIndex={-1}>
        One heading
      </Heading>
      <Heading level={2} id="two" tabIndex={-1}>
        Two heading
      </Heading>
    </>
  )
}
const router = createRouter({
  routeTree: createRootRoute({ component: Fixture }),
  history: createMemoryHistory(),
})
createRoot(document.getElementById('root')!).render(<RouterProvider router={router} />)
