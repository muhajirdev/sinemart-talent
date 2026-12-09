// 2026-12-09 (Muajir: "lets use ui-sdk", "unslop it"): thin wrappers over ui-sdk parts so the
// page reads like plain controls. Styling comes from @ui-sdk/core/web.css plus styles.css.
import { Select, SelectContent, SelectGroup, SelectGroupLabel, SelectItem, SelectItemIndicator, SelectTrigger, SelectValue } from '@ui-sdk/react/select'
import { SegmentedControl, SegmentedControlIndicator, SegmentedControlItem } from '@ui-sdk/react/segmented-control'
import { Slider, SliderControl, SliderIndicator, SliderThumb, SliderTrack } from '@ui-sdk/react/slider'
import { Tabs, TabsList, TabsTab } from '@ui-sdk/react/tabs'

export type Opt = { value: string; label: string }
const ALL = '__all__' // ui-sdk needs a real value; '' in the page means "all"

export function Pick({ value, onChange, options, groups, label }: { value: string; onChange: (v: string) => void; options?: Opt[]; groups?: { label: string; options: Opt[] }[]; label: string }) {
  const wrap = (o: Opt) => ({ ...o, value: o.value || ALL })
  const item = (o: Opt) => (
    <SelectItem key={o.value} value={o.value || ALL}>{o.label}<SelectItemIndicator /></SelectItem>
  )
  const all = [...(options ?? []), ...(groups ?? []).flatMap((g) => g.options)].map(wrap)
  return (
    <Select items={all} value={value || ALL} onValueChange={(v) => onChange(v == null || v === ALL ? '' : String(v))}>
      <SelectTrigger aria-label={label} className="pick"><SelectValue /></SelectTrigger>
      <SelectContent className="pick-list">
        {(options ?? []).map(item)}
        {(groups ?? []).filter((g) => g.options.length).map((g) => (
          <SelectGroup key={g.label}><SelectGroupLabel>{g.label}</SelectGroupLabel>{g.options.map(item)}</SelectGroup>
        ))}
      </SelectContent>
    </Select>
  )
}

export function Seg<T extends string>({ value, onChange, options, label }: { value: T; onChange: (v: T) => void; options: { value: T; label: string }[]; label: string }) {
  return (
    <SegmentedControl aria-label={label} value={value} onValueChange={(v) => v != null && onChange(v as T)} className="segc">
      <SegmentedControlIndicator />
      {options.map((o) => <SegmentedControlItem key={o.value} value={o.value}>{o.label}</SegmentedControlItem>)}
    </SegmentedControl>
  )
}

export function Range({ value, onChange, min, max, labels }: { value: number | [number, number]; onChange: (v: number | [number, number]) => void; min: number; max: number; labels: string[] }) {
  const thumbs = Array.isArray(value) ? 2 : 1
  return (
    <Slider value={value} min={min} max={max} onValueChange={(v) => onChange(v as number | [number, number])} className="range">
      <SliderControl>
        <SliderTrack>
          <SliderIndicator />
          {Array.from({ length: thumbs }, (_, i) => <SliderThumb key={i} index={i} aria-label={labels[i]} />)}
        </SliderTrack>
      </SliderControl>
    </Slider>
  )
}

export function TabBar<T extends string>({ value, onChange, tabs, label }: { value: T; onChange: (v: T) => void; tabs: readonly (readonly [T, string])[]; label: string }) {
  return (
    <Tabs value={value} onValueChange={(v) => v != null && onChange(v as T)} className="tabbar">
      <TabsList aria-label={label}>
        {tabs.map(([t, l]) => <TabsTab key={t} value={t}>{l}</TabsTab>)}
      </TabsList>
    </Tabs>
  )
}
