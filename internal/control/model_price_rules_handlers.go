package control

import (
	"fmt"

	"strconv"

	"github.com/gin-gonic/gin"

	app_errors "gpt-load/internal/platform/errors"
	"gpt-load/internal/platform/response"
)

func (s *Server) handleSearchModelPriceCatalog(c *gin.Context) {
	values, apiErr := parseCollectionQueryValues(
		c.Request.URL.RawQuery,
		c.Request.URL.ForceQuery,
		"q",
		"limit",
	)
	if apiErr != nil {
		writeServiceError(c, "search_model_price_catalog", apiErr)
		return
	}
	search, ok := collectionQueryText(values, "q", maxModelPriceSearchRunes)
	if !ok {
		writeServiceError(c, "search_model_price_catalog", app_errors.ErrValidation)
		return
	}
	limit := defaultCatalogSearchLimit
	if rawLimit, present := singleQueryValue(values, "limit"); present {
		parsed, err := strconv.Atoi(rawLimit)
		if err != nil || parsed <= 0 || parsed > maxCatalogSearchLimit {
			writeServiceError(c, "search_model_price_catalog", app_errors.ErrValidation)
			return
		}
		limit = parsed
	}
	result, err := s.service.SearchModelPriceCatalog(c.Request.Context(), search, limit)
	if err != nil {
		writeServiceError(c, "search_model_price_catalog", err)
		return
	}
	response.SuccessI18n(c, "common.success", result)
}

func (s *Server) handleListModelPriceRules(c *gin.Context) {
	values, apiErr := parseCollectionQueryValues(
		c.Request.URL.RawQuery,
		c.Request.URL.ForceQuery,
		"search",
	)
	if apiErr != nil {
		writeServiceError(c, "list_model_price_rules", apiErr)
		return
	}
	search, ok := collectionQueryText(values, "search", maxModelPriceSearchRunes)
	if !ok {
		writeServiceError(c, "list_model_price_rules", app_errors.ErrValidation)
		return
	}
	result, err := s.service.ListModelPriceRules(c.Request.Context(), search)
	if err != nil {
		writeServiceError(c, "list_model_price_rules", err)
		return
	}
	response.SuccessI18n(c, "common.success", result)
}

func (s *Server) handleCreateModelPriceRule(c *gin.Context) {
	if !requireEmptyQuery(c, "create_model_price_rule") {
		return
	}
	var request ModelPriceRuleUpsertRequest
	if err := bindStrictJSON(c, &request); err != nil {
		writeServiceError(c, "create_model_price_rule", mapControlJSONError(err))
		return
	}
	result, err := s.service.CreateModelPriceRule(c.Request.Context(), request)
	if err != nil {
		writeServiceError(c, "create_model_price_rule", err)
		return
	}
	setMutationResourceLocator(c, fmt.Sprintf("model-price-rule:%d", result.ID))
	response.SuccessI18n(c, "common.success", result)
}

func (s *Server) handleUpdateModelPriceRule(c *gin.Context) {
	id, err := parseModelPriceRowID(c.Param("id"))
	if err != nil {
		writeServiceError(c, "update_model_price_rule", app_errors.ErrBadRequest)
		return
	}
	setMutationResourceLocator(c, fmt.Sprintf("model-price-rule:%d", id))
	if !requireEmptyQuery(c, "update_model_price_rule") {
		return
	}
	var request ModelPriceRuleUpsertRequest
	if err := bindStrictJSON(c, &request); err != nil {
		writeServiceError(c, "update_model_price_rule", mapControlJSONError(err))
		return
	}
	result, err := s.service.UpdateModelPriceRule(c.Request.Context(), id, request)
	if err != nil {
		writeServiceError(c, "update_model_price_rule", err)
		return
	}
	response.SuccessI18n(c, "common.success", result)
}

func (s *Server) handleDeleteModelPriceRule(c *gin.Context) {
	id, err := parseModelPriceRowID(c.Param("id"))
	if err != nil {
		writeServiceError(c, "delete_model_price_rule", app_errors.ErrBadRequest)
		return
	}
	setMutationResourceLocator(c, fmt.Sprintf("model-price-rule:%d", id))
	if !requireEmptyQuery(c, "delete_model_price_rule") {
		return
	}
	if err := s.service.DeleteModelPriceRule(c.Request.Context(), id); err != nil {
		writeServiceError(c, "delete_model_price_rule", err)
		return
	}
	response.SuccessI18n(c, "common.success", nil)
}

func (s *Server) handlePreviewModelPriceMatch(c *gin.Context) {
	if !requireEmptyQuery(c, "preview_model_price_match") {
		return
	}
	var request ModelPriceMatchPreviewRequest
	if err := bindStrictJSON(c, &request); err != nil {
		writeServiceError(c, "preview_model_price_match", mapControlJSONError(err))
		return
	}
	result, err := s.service.PreviewModelPriceMatch(c.Request.Context(), request)
	if err != nil {
		writeServiceError(c, "preview_model_price_match", err)
		return
	}
	response.SuccessI18n(c, "common.success", result)
}
