import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './buddhism.css'
import BuddhistChat from './BuddhistChat.jsx'

createRoot(document.getElementById('root')).render(
  <StrictMode>
    <BuddhistChat />
  </StrictMode>,
)
