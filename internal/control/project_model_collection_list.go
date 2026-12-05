package control

import (
	"context"
	"fmt"
	"sort"
	"strings"

	"gpt-load/internal/catalog"
	app_errors "gpt-load/internal/platform/errors"
	"gpt-load/internal/pricing"
	"gpt-load/internal/protocol"
	"gpt-load/internal/storage/models"
)

func loadProjectModelListRecords(
	ctx context.Context,
	s *Service,
	query ProjectModelListQuery,
	catalogSnapshot *catalog.Snapshot,
	groups []models.Group,
	prices []models.ModelPrice,
	protocolOverrides map[uint][]protocol.Protocol,
) (map[string]*projectModelRecord, map[pricing.Identity]modelPriceListRecord, error) {
	references, err := buildPriceReferenceSnapshot(groups)
	if err != nil {
		return nil, nil, err
	}
	groupRecords, groupDTOs, err := projectModelGroups(
		groups, s.channelRegistry,
		protocolOverrides, query.AccessKeyID == nil,
	)
	if err != nil {
		return nil, nil, err
	}
	priceRecords := make(map[pricing.Identity]modelPriceListRecord, len(prices))
	for _, row := range prices {
		identity, err := PriceIdentityForChannelModel(row.ChannelID, row.ModelID)
		if err != nil {
			return nil, nil, fmt.Errorf("validate persisted price identity: %w", app_errors.ErrInternalServer)
		}
		if query.AccessKeyID != nil {
			if _, referenced := references.references[identity]; !referenced {
				continue
			}
		}
		if _, duplicate := priceRecords[identity]; duplicate {
			return nil, nil, fmt.Errorf("duplicate persisted price identity: %w", app_errors.ErrInternalServer)
		}
		record, err := projectModelPriceRow(row, references, catalogSnapshot)
		if err != nil {
			return nil, nil, err
		}
		priceRecords[identity] = record
	}
	records := make(map[string]*projectModelRecord)
	for _, group := range groupRecords {
		if !projectModelGroupVisible(group.row, query.GroupStatus) {
			continue
		}
		for _, model := range group.models {
			if err := ctx.Err(); err != nil {
				return nil, nil, err
			}
			identity, err := PriceIdentityForChannelModel(group.row.ChannelID, model.ID)
			if err != nil {
				return nil, nil, fmt.Errorf("validate group %d model %q: %w", group.row.ID, model.ID, app_errors.ErrInternalServer)
			}
			priceRecord, exists := priceRecords[identity]
			if !exists {
				return nil, nil, fmt.Errorf("missing model price row for %s: %w", identity.ModelID, app_errors.ErrInternalServer)
			}
			clientModel := model.ID
			if strings.TrimSpace(model.Alias) != "" {
				clientModel = model.Alias
			}
			root := records[clientModel]
			if root == nil {
				root = &projectModelRecord{
					clientModel: clientModel,
					protocols:   []protocol.Protocol{},
					upstreams:   make(map[pricing.Identity]*projectModelUpstreamRecord),
				}
				records[clientModel] = root
			}
			root.protocols = mergeProjectModelProtocols(root.protocols, group.dto.ClientProtocols)
			upstream := root.upstreams[identity]
			if upstream == nil {
				affectedGroups, err := projectModelAffectedGroups(identity, references, groupDTOs)
				if err != nil {
					return nil, nil, err
				}
				upstream = &projectModelUpstreamRecord{
					modelID: model.ID, aliasApplied: strings.TrimSpace(model.Alias) != "",
					price: priceRecord.dto, affectedGroups: affectedGroups,
					catalogReference: projectModelCatalogReference(priceRecord.dto, identity, catalogSnapshot),
					groupSeen:        make(map[uint]struct{}),
				}
				root.upstreams[identity] = upstream
			}
			if _, duplicate := upstream.groupSeen[group.row.ID]; !duplicate {
				upstream.groupSeen[group.row.ID] = struct{}{}
				upstream.routeGroups = append(upstream.routeGroups, group.dto)
			}
		}
	}
	return records, priceRecords, nil
}

func mapProjectModelListResult(
	s *Service,
	query ProjectModelListQuery,
	catalogSnapshot *catalog.Snapshot,
	records map[string]*projectModelRecord,
	priceRecords map[pricing.Identity]modelPriceListRecord,
) (ProjectModelListResponse, error) {
	summary := projectModelSummary(records, priceRecords)
	result := make([]ProjectModelDTO, 0, len(records))
	for _, record := range records {
		dto := ProjectModelDTO{
			ClientModel:    record.clientModel,
			Protocols:      append([]protocol.Protocol(nil), record.protocols...),
			UpstreamModels: []ProjectUpstreamModelDTO{},
		}
		for _, upstream := range record.upstreams {
			if !projectModelPricingVisible(upstream.price.PricingStatus, query.PricingStatus) {
				continue
			}
			sortProjectModelGroups(upstream.routeGroups)
			routeGroups := []ProjectModelGroupDTO{}
			affectedGroups := []ProjectModelGroupDTO{}
			if query.AccessKeyID == nil {
				routeGroups = append(routeGroups, upstream.routeGroups...)
				affectedGroups = append(affectedGroups, upstream.affectedGroups...)
			}
			upstreamDTO := ProjectUpstreamModelDTO{
				ModelID: upstream.modelID, AliasApplied: upstream.aliasApplied,
				Price: upstream.price, RouteGroups: routeGroups,
				AffectedGroups:   affectedGroups,
				CatalogReference: upstream.catalogReference,
			}
			dto.UpstreamModels = append(dto.UpstreamModels, upstreamDTO)
		}
		sort.SliceStable(dto.UpstreamModels, func(left, right int) bool {
			if dto.UpstreamModels[left].ModelID != dto.UpstreamModels[right].ModelID {
				return dto.UpstreamModels[left].ModelID < dto.UpstreamModels[right].ModelID
			}
			return dto.UpstreamModels[left].Price.ChannelID < dto.UpstreamModels[right].Price.ChannelID
		})
		if len(dto.UpstreamModels) == 0 || !projectModelSearchMatch(dto, query.Search) {
			continue
		}
		result = append(result, dto)
	}
	sort.SliceStable(result, func(left, right int) bool { return result[left].ClientModel < result[right].ClientModel })
	totalItems := int64(len(result))
	start := (query.Page - 1) * query.PageSize
	end := start + query.PageSize
	if start > totalItems {
		start = totalItems
	}
	if end > totalItems {
		end = totalItems
	}
	items := append([]ProjectModelDTO{}, result[start:end]...)
	catalogStatus := ProjectModelCatalogStatusDTO{Available: catalogSnapshot != nil}
	if s.catalogSync != nil {
		status := s.catalogSync.readStatus()
		catalogStatus.CheckedAtMS = status.CheckedAtMS
		catalogStatus.SuccessfulFetchAtMS = status.SuccessfulFetchAtMS
		catalogStatus.ErrorCode = status.ErrorCode
	}
	return ProjectModelListResponse{
		Summary: summary, Catalog: catalogStatus, Items: items,
		Pagination: ProjectModelPaginationDTO{
			Page: query.Page, PageSize: query.PageSize,
			TotalItems: totalItems, TotalPages: projectModelTotalPages(totalItems, query.PageSize),
		},
	}, nil
}
