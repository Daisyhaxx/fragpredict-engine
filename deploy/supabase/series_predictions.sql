-- FragPredict: 'series_predictions' tablosu (harita dizilimi + seri tahminleri) ve en az yetki.
-- predictions_rls.sql ile aynı ilke: API'nin publishable anahtarı ('anon' rolü) SADECE
-- satır ekleyebilir; okuma, güncelleme, silme yok.
-- Supabase Dashboard -> SQL Editor'de bir kez çalıştırılır; tekrar çalıştırmak güvenli.

create table if not exists public.series_predictions (
    id                            bigint generated always as identity primary key,
    created_at                    timestamptz not null default now(),
    team1                         text not null,
    team2                         text not null,
    best_of                       smallint not null,
    lineup_source                 text not null,   -- 'model' (veto modeli seçti) / 'manual' (elle girildi)
    lineup                        jsonb not null,  -- [{map, role: pick|decider, in_veto_probability, team1_win_probability}]
    lineup_probability            double precision, -- bu harita kümesinin birlikte gelme olasılığı
    team1_win_probability         double precision not null, -- bu dizilimle seri
    team2_win_probability         double precision not null,
    predicted_winner              text not null,
    score_probabilities           jsonb not null,  -- bu dizilimle skor dağılımı
    overall_team1_win_probability double precision not null, -- dizilim belirsizliği dahil seri
    map_probabilities             jsonb not null,  -- havuzdaki her harita: gelme / oynanma / kazanma
    model_name                    text not null
);

alter table public.series_predictions enable row level security;

revoke all on table public.series_predictions from anon, authenticated;
grant insert on table public.series_predictions to anon;

drop policy if exists "anon_insert_only" on public.series_predictions;
create policy "anon_insert_only" on public.series_predictions
    for insert to anon
    with check (
        best_of in (1, 3, 5)
        and lineup_source in ('model', 'manual')
        and team1_win_probability between 0 and 1
        and team2_win_probability between 0 and 1
        and overall_team1_win_probability between 0 and 1
        and (lineup_probability is null or lineup_probability between 0 and 1)
    );

-- Kontrol: "anon_insert_only" dışında anon/public rolüne SELECT/UPDATE/DELETE veren
-- bir kural görünüyorsa kaldırılmalı.
select policyname, cmd, roles
from pg_policies
where schemaname = 'public' and tablename = 'series_predictions';
