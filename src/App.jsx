import { JuicyButton } from './JuicyButton.jsx'

export default function App() {
  return (
    <div className="stage">
      <div className="eyebrow">One Very Important CTA</div>
      <JuicyButton onClick={() => console.log('clicked')}>
        Begin
      </JuicyButton>
    </div>
  )
}
