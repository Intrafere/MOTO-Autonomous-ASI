import React, { useId } from 'react';
import './HolidayBanner.css';

// Release-highlights holiday scene. The drawing is decorative; the greeting is real text.
const STARS = [
  [60, 40], [130, 92], [205, 28], [318, 70], [392, 26], [455, 96], [540, 30], [612, 62],
  [690, 24], [748, 88], [830, 44], [905, 100], [968, 30], [1064, 66], [1140, 36],
];
const SNOW = [
  [48, 0, 9], [112, 3.5, 11], [176, 6, 10], [262, 1.5, 12], [330, 7.5, 9], [398, 4, 13],
  [452, 0.8, 10], [508, 8, 12], [566, 2.6, 9], [624, 5.4, 11], [684, 0.3, 13], [742, 6.8, 10],
  [802, 3, 12], [866, 8.6, 9], [930, 1.1, 11], [992, 5, 10], [1058, 7, 12], [1122, 2.2, 9],
];
const FIREWORKS = [
  { x: 372, y: 84, size: 46, color: '#ffd166', delay: 0 },
  { x: 838, y: 78, size: 52, color: '#1eff1c', delay: 1.3 },
  { x: 726, y: 46, size: 28, color: '#ff6b81', delay: 2.4 },
  { x: 478, y: 44, size: 26, color: '#9bb5ff', delay: 3.1 },
];
const RAYS = Array.from({ length: 12 }, (_, index) => index * 30);
const ORNAMENTS = [
  { x: 0, y: -122, symbol: 'π', color: '#ff6b81' },
  { x: -19, y: -88, symbol: '∑', color: '#ffd166' },
  { x: 20, y: -80, symbol: '∞', color: '#9bb5ff' },
  { x: -34, y: -42, symbol: '∀', color: '#9bb5ff' },
  { x: 2, y: -48, symbol: '∫', color: '#ff6b81' },
  { x: 37, y: -38, symbol: '√', color: '#ffd166' },
];
const PINES = [[330, 262, 0.42], [402, 268, 0.3], [520, 272, 0.24], [668, 272, 0.26], [792, 267, 0.32], [872, 260, 0.44]];

function PineShape() {
  return (
    <>
      <rect x="-7" y="-12" width="14" height="20" fill="#5b3a24" />
      <path d="M0 -168 L34 -112 L19 -112 L50 -64 L30 -64 L66 -10 L-66 -10 L-30 -64 L-50 -64 L-19 -112 L-34 -112 Z" fill="#12613a" />
      <path d="M0 -168 L34 -112 L19 -112 L50 -64 L30 -64 L66 -10 L0 -10 Z" fill="#0d4a2d" />
      <path d="M0 -168 L13 -146 Q0 -138 -13 -146 Z" fill="#f4f8ff" />
    </>
  );
}

function DecoratedTree({ x, y }) {
  return (
    <g transform={`translate(${x} ${y}) scale(1.22)`}>
      <PineShape />
      <path d="M-24 -104 Q2 -92 25 -102 M-38 -68 Q0 -50 40 -68 M-54 -22 Q0 -4 54 -24" fill="none" stroke="#ffe9a8" strokeWidth="2" strokeDasharray="1 7" strokeLinecap="round" className="holiday-lights" />
      {ORNAMENTS.map(({ x: ox, y: oy, symbol, color }) => (
        <g key={symbol} transform={`translate(${ox} ${oy})`}>
          <circle r="9" fill={color} />
          <text y="4" textAnchor="middle" fontSize="11" fontWeight="800" fill="#14162b">{symbol}</text>
        </g>
      ))}
      <path className="holiday-star" d="M0 -190 L5.3 -175.3 L20.9 -174.8 L8.6 -165.2 L12.9 -150.2 L0 -159 L-12.9 -150.2 L-8.6 -165.2 L-20.9 -174.8 L-5.3 -175.3 Z" fill="#ffd166" />
    </g>
  );
}

function Gift({ x, y, width, height, color, ribbon }) {
  return (
    <g transform={`translate(${x} ${y})`}>
      <rect y={-height} width={width} height={height} rx="3" fill={color} />
      <rect x={width / 2 - 3} y={-height} width="6" height={height} fill={ribbon} />
      <path d={`M${width / 2} ${-height} q-13 -13 -14 -3 q1 5 14 3 q13 -13 14 -3 q-1 5 -14 3`} fill={ribbon} />
    </g>
  );
}

function Firework({ x, y, size, color, delay }) {
  return (
    <g transform={`translate(${x} ${y})`}>
      <g className="holiday-firework" style={{ animationDelay: `${delay}s` }}>
        {RAYS.map((angle, index) => {
          const reach = index % 2 ? size * 0.68 : size;
          return (
            <g key={angle} transform={`rotate(${angle})`}>
              <line x1={size * 0.24} x2={reach - 5} stroke={color} strokeWidth="2.4" strokeLinecap="round" />
              <circle cx={reach} r="2.4" fill="#fff" />
            </g>
          );
        })}
      </g>
    </g>
  );
}

export default function HolidayBanner({ year }) {
  const id = useId();
  const sky = `${id}-sky`;
  const aurora = `${id}-aurora`;

  return (
    <div className="holiday-banner">
      <svg className="holiday-banner__scene" viewBox="0 0 1200 300" preserveAspectRatio="xMidYMax slice" aria-hidden="true" focusable="false">
        <defs>
          <linearGradient id={sky} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0" stopColor="#090b24" />
            <stop offset="0.65" stopColor="#17224d" />
            <stop offset="1" stopColor="#2a3f6e" />
          </linearGradient>
          <linearGradient id={aurora} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0" stopColor="#1eff1c" stopOpacity="0" />
            <stop offset="0.6" stopColor="#1eff9c" stopOpacity="0.24" />
            <stop offset="1" stopColor="#6f8cff" stopOpacity="0" />
          </linearGradient>
        </defs>
        <rect width="1200" height="300" fill={`url(#${sky})`} />
        <path d="M0 96 Q180 20 380 84 T760 70 T1200 58 V178 Q980 128 770 172 T360 176 T0 190 Z" fill={`url(#${aurora})`} />
        {STARS.map(([x, y]) => <circle key={`${x}-${y}`} cx={x} cy={y} r="1.6" fill="#fff" opacity="0.8" />)}
        {FIREWORKS.map((firework) => <Firework key={firework.x} {...firework} />)}
        <path d="M0 246 Q190 204 400 246 T820 244 T1200 232 V300 H0 Z" fill="#9db4dd" />
        {PINES.map(([x, y, scale]) => <g key={x} transform={`translate(${x} ${y}) scale(${scale})`}><PineShape /></g>)}
        <path d="M0 270 Q160 240 340 268 T700 272 T1010 260 T1200 264 V300 H0 Z" fill="#eef4ff" />
        <DecoratedTree x={170} y={268} />
        <DecoratedTree x={1030} y={272} />
        <Gift x={246} y={278} width={40} height={30} color="#d7263d" ribbon="#ffd166" />
        <Gift x={62} y={282} width={34} height={24} color="#3f63e0" ribbon="#eef4ff" />
        <Gift x={924} y={280} width={36} height={26} color="#6b3fd4" ribbon="#ffd166" />
        <Gift x={1108} y={284} width={42} height={32} color="#d7263d" ribbon="#eef4ff" />
        {SNOW.map(([x, delay, duration]) => (
          <circle key={x} className="holiday-snow" cx={x} cy={(x * 7) % 230} r={x % 4 ? 2.2 : 3} fill="#fff" style={{ animationDelay: `-${delay}s`, animationDuration: `${duration}s` }} />
        ))}
      </svg>
      <div className="holiday-banner__greeting">
        <p className="holiday-banner__title">Happy Holidays</p>
        <p className="holiday-banner__year">and a Happy New Year {year}!</p>
      </div>
    </div>
  );
}
