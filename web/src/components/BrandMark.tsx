export function BrandMark({size = 24}: {size?: number}) {
  return (
    <svg width={size} height={size} viewBox="0 0 40 40" fill="none" aria-hidden="true">
      <rect width="40" height="40" rx="6" fill="#181A1F" stroke="#2C303A" strokeWidth="1.5"/>
      <circle cx="19" cy="19" r="10.5" stroke="#EEECE6" strokeWidth="2.3"/>
      <circle cx="22.5" cy="22.5" r="5.5" stroke="#EEECE6" strokeWidth="1.8" strokeOpacity="0.78"/>
      <circle cx="27.5" cy="12.5" r="2.75" fill="#E85535"/>
    </svg>
  );
}
